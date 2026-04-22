from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from ..store.pgvector import Hit, PgVectorStore


_WORD = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    # cheap-and-cheerful; for English bench corpora this is fine.
    # NB: we used to lowercase + strip stopwords here. Removing stopwords hurt
    # FiQA noticeably because finance terms like "to" / "for" actually carry
    # signal in some queries. Left lowercase only.
    return [t.lower() for t in _WORD.findall(text)]


@dataclass
class BM25Retriever:
    store: PgVectorStore

    def __post_init__(self) -> None:
        rows = self.store.all_texts()
        self._ids = [(r[0], r[1], r[2]) for r in rows]
        corpus = [_tokenize(t) for _, _, t in rows]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self._bm25.get_scores(_tokenize(query))
        top = scores.argsort()[::-1][:k]
        out: list[Hit] = []
        for i in top:
            cid, did, text = self._ids[i]
            out.append(Hit(chunk_id=cid, doc_id=did, score=float(scores[i]), text=text))
        return out
