"""Pluggable chunkers. Each implements `chunk(text: str) -> Iterable[str]`."""

from __future__ import annotations

from typing import Protocol

from .fixed import FixedChunker
from .semantic import SemanticChunker
from .sliding import SlidingChunker


class Chunker(Protocol):
    def chunk(self, text: str) -> list[str]: ...


def build_chunker(kind: str, **kwargs) -> Chunker:
    if kind == "fixed":
        return FixedChunker(max_tokens=kwargs.get("max_tokens", 512))
    if kind == "sliding":
        return SlidingChunker(
            max_tokens=kwargs.get("max_tokens", 512),
            overlap=kwargs.get("overlap", 64),
        )
    if kind == "semantic":
        return SemanticChunker(target_tokens=kwargs.get("max_tokens", 512))
    raise ValueError(f"unknown chunker: {kind}")


__all__ = ["Chunker", "FixedChunker", "SlidingChunker", "SemanticChunker", "build_chunker"]
