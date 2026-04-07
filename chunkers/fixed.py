from __future__ import annotations

import tiktoken


class FixedChunker:
    def __init__(self, max_tokens: int = 512, encoding: str = "cl100k_base"):
        self.max_tokens = max_tokens
        self.enc = tiktoken.get_encoding(encoding)

    def chunk(self, text: str) -> list[str]:
        toks = self.enc.encode(text)
        return [
            self.enc.decode(toks[i : i + self.max_tokens])
            for i in range(0, len(toks), self.max_tokens)
        ]
