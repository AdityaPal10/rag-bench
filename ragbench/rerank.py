from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .store.pgvector import Hit

if TYPE_CHECKING:
    from FlagEmbedding import FlagReranker


@dataclass
class CrossEncoderReranker:
    model_name: str = "BAAI/bge-reranker-base"
    use_fp16: bool = True

    def __post_init__(self) -> None:
        try:
            from FlagEmbedding import FlagReranker
        except ImportError as e:
            raise RuntimeError(
                "rerank.py needs the [rerank] extra: pip install '.[rerank]'"
            ) from e
        self._model: FlagReranker = FlagReranker(self.model_name, use_fp16=self.use_fp16)

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if len(hits) <= top_k:
            return hits
        pairs = [[query, h.text] for h in hits]
        scores = self._model.compute_score(pairs, normalize=True)
        rescored = [
            Hit(chunk_id=h.chunk_id, doc_id=h.doc_id, score=float(s), text=h.text)
            for h, s in zip(hits, scores)
        ]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]
