from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import psycopg
from pgvector.psycopg import register_vector


@dataclass(frozen=True)
class StoreConfig:
    dsn: str = "postgresql://rag:rag@localhost:5433/ragbench"
    table: str = "chunks"
    dim: int = 384
    index_kind: str = "hnsw"  # "hnsw" | "ivfflat" | "none"


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    text: str


class PgVectorStore:
    """Thin wrapper around pgvector. Not trying to abstract over multiple stores —
    the point of the benchmark is to pin one and sweep the other knobs.
    """

    def __init__(self, cfg: StoreConfig | None = None):
        self.cfg = cfg or StoreConfig()
        self.conn = psycopg.connect(self.cfg.dsn, autocommit=False)
        register_vector(self.conn)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.cfg.table} (
                    chunk_id  TEXT PRIMARY KEY,
                    doc_id    TEXT NOT NULL,
                    text      TEXT NOT NULL,
                    embedding vector({self.cfg.dim})
                )
                """
            )
        self.conn.commit()

    def reset(self) -> None:
        """Wipe the table. Used at the start of each benchmark run."""
        with self.conn.cursor() as cur:
            cur.execute(f"TRUNCATE {self.cfg.table}")
        self.conn.commit()

    def insert(
        self,
        rows: Iterable[tuple[str, str, str, np.ndarray]],
        batch_size: int = 256,
    ) -> int:
        """Bulk insert (chunk_id, doc_id, text, embedding) tuples."""
        n = 0
        batch: list[tuple[str, str, str, np.ndarray]] = []
        with self.conn.cursor() as cur:
            for r in rows:
                batch.append(r)
                if len(batch) >= batch_size:
                    cur.executemany(
                        f"INSERT INTO {self.cfg.table}(chunk_id, doc_id, text, embedding) "
                        f"VALUES (%s, %s, %s, %s) ON CONFLICT (chunk_id) DO NOTHING",
                        batch,
                    )
                    n += len(batch)
                    batch.clear()
            if batch:
                cur.executemany(
                    f"INSERT INTO {self.cfg.table}(chunk_id, doc_id, text, embedding) "
                    f"VALUES (%s, %s, %s, %s) ON CONFLICT (chunk_id) DO NOTHING",
                    batch,
                )
                n += len(batch)
        self.conn.commit()
        return n

    def build_index(self) -> None:
        if self.cfg.index_kind == "none":
            return
        idx = (
            "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
            f"ON {self.cfg.table} USING {self.cfg.index_kind} (embedding vector_cosine_ops)"
        )
        # HNSW build params — fairly tame defaults. Tune m/ef_construction if recall lags.
        if self.cfg.index_kind == "hnsw":
            idx += " WITH (m = 16, ef_construction = 64)"
        elif self.cfg.index_kind == "ivfflat":
            idx += " WITH (lists = 100)"
        with self.conn.cursor() as cur:
            cur.execute(idx)
        self.conn.commit()

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[Hit]:
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT chunk_id, doc_id, text, 1 - (embedding <=> %s) AS score
                FROM {self.cfg.table}
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vec, query_vec, k),
            )
            rows = cur.fetchall()
        return [Hit(chunk_id=r[0], doc_id=r[1], score=float(r[3]), text=r[2]) for r in rows]

    def all_texts(self) -> list[tuple[str, str, str]]:
        """Return (chunk_id, doc_id, text) for every row. Used to build BM25 in-memory."""
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT chunk_id, doc_id, text FROM {self.cfg.table} ORDER BY chunk_id"
            )
            return [(r[0], r[1], r[2]) for r in cur.fetchall()]

    def close(self) -> None:
        self.conn.close()
