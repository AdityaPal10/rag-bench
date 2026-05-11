from __future__ import annotations

from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from .store.pgvector import PgVectorStore


def ingest_corpus(
    store: PgVectorStore,
    docs: Iterable[tuple[str, str]],  # (doc_id, text)
    chunker,
    embedder_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 64,
) -> int:
    """Chunk, embed, and write into the store. Returns total chunks written."""
    model = SentenceTransformer(embedder_name)

    pending_texts: list[str] = []
    pending_meta: list[tuple[str, str]] = []  # (chunk_id, doc_id)
    pending_chunks: list[str] = []

    written = 0

    def flush():
        nonlocal pending_texts, pending_meta, pending_chunks, written
        if not pending_texts:
            return
        vecs = model.encode(
            pending_texts, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        rows = [
            (cid, did, text, vec)
            for (cid, did), text, vec in zip(pending_meta, pending_chunks, vecs)
        ]
        written += store.insert(rows, batch_size=batch_size)
        pending_texts.clear()
        pending_meta.clear()
        pending_chunks.clear()

    for doc_id, text in tqdm(docs, desc="ingest"):
        for i, chunk in enumerate(chunker.chunk(text)):
            pending_texts.append(chunk)
            pending_chunks.append(chunk)
            pending_meta.append((f"{doc_id}#{i}", doc_id))
            if len(pending_texts) >= batch_size * 4:
                flush()

    flush()
    store.build_index()
    return written
