from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from ..store.pgvector import Hit, PgVectorStore


@dataclass
class DenseRetriever:
    store: PgVectorStore
    model_name: str = "BAAI/bge-small-en-v1.5"

    def __post_init__(self) -> None:
        self._model = SentenceTransformer(self.model_name)

    def encode(self, text: str) -> np.ndarray:
        return self._model.encode(text, normalize_embeddings=True)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self.encode(query)
        return self.store.search(q, k=k)
