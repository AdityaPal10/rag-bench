from __future__ import annotations

import tiktoken


class SlidingChunker:
    """Token-count windows with overlap. The boring chunker that's hard to beat."""

    def __init__(self, max_tokens: int = 512, overlap: int = 64, encoding: str = "cl100k_base"):
        if overlap >= max_tokens:
            raise ValueError("overlap must be < max_tokens")
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.enc = tiktoken.get_encoding(encoding)

    def chunk(self, text: str) -> list[str]:
        toks = self.enc.encode(text)
        if not toks:
            return []
        step = self.max_tokens - self.overlap
        out = []
        for i in range(0, len(toks), step):
            window = toks[i : i + self.max_tokens]
            if not window:
                break
            out.append(self.enc.decode(window))
            if i + self.max_tokens >= len(toks):
                break
        return out
