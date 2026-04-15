from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import tiktoken
from sentence_transformers import SentenceTransformer


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass
class SemanticChunker:
    """Greedy: walk sentences, embed each, start a new chunk when the cosine
    between the new sentence and the running chunk centroid drops below a
    percentile of the rolling distribution.

    Inspired by Greg Kamradt's writeup, modified to also cap by token budget so
    a single rambling paragraph doesn't produce a chunk that overflows the
    embedder.
    """

    target_tokens: int = 512
    percentile: float = 0.85
    encoder_name: str = "BAAI/bge-small-en-v1.5"

    def __post_init__(self) -> None:
        self._enc = tiktoken.get_encoding("cl100k_base")
        self._model = SentenceTransformer(self.encoder_name)

    def chunk(self, text: str) -> list[str]:
        sents = [s.strip() for s in _SENT.split(text) if s.strip()]
        if not sents:
            return [text] if text.strip() else []
        if len(sents) == 1:
            return sents

        vecs = self._model.encode(sents, normalize_embeddings=True, show_progress_bar=False)
        gaps = [
            float(1.0 - np.dot(vecs[i], vecs[i + 1]))
            for i in range(len(sents) - 1)
        ]
        # threshold = percentile of pairwise distances
        thresh = float(np.quantile(gaps, self.percentile)) if gaps else 1.0

        out: list[str] = []
        buf: list[str] = []
        buf_tokens = 0
        for i, s in enumerate(sents):
            s_tokens = len(self._enc.encode(s))
            should_split = (
                buf and (
                    buf_tokens + s_tokens > self.target_tokens
                    or (i > 0 and gaps[i - 1] > thresh)
                )
            )
            if should_split:
                out.append(" ".join(buf))
                buf = []
                buf_tokens = 0
            buf.append(s)
            buf_tokens += s_tokens
        if buf:
            out.append(" ".join(buf))
        return out
