from __future__ import annotations

from dataclasses import dataclass

from ..store.pgvector import Hit
from .bm25 import BM25Retriever
from .dense import DenseRetriever


@dataclass
class HybridRetriever:
    """Reciprocal rank fusion. Beats linear-weight combinations in my hands;
    no normalization needed, and the constant k controls how aggressively the
    tail of each list gets discounted.

    Cormack, Clarke & Buettcher (2009).
    """

    bm25: BM25Retriever
    dense: DenseRetriever
    k_constant: int = 60  # the classic rrf constant

    def search(self, query: str, k: int = 10, candidates: int = 50) -> list[Hit]:
        bm = self.bm25.search(query, k=candidates)
        dn = self.dense.search(query, k=candidates)

        ranks: dict[str, dict[str, object]] = {}
        for rank, hit in enumerate(bm):
            ranks.setdefault(hit.chunk_id, {"hit": hit, "score": 0.0})
            ranks[hit.chunk_id]["score"] = float(ranks[hit.chunk_id]["score"]) + 1.0 / (
                self.k_constant + rank + 1
            )
        for rank, hit in enumerate(dn):
            ranks.setdefault(hit.chunk_id, {"hit": hit, "score": 0.0})
            ranks[hit.chunk_id]["score"] = float(ranks[hit.chunk_id]["score"]) + 1.0 / (
                self.k_constant + rank + 1
            )

        merged: list[Hit] = []
        for cid in ranks:
            base: Hit = ranks[cid]["hit"]  # type: ignore[assignment]
            merged.append(
                Hit(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    score=float(ranks[cid]["score"]),
                    text=base.text,
                )
            )
        merged.sort(key=lambda h: h.score, reverse=True)
        return merged[:k]
