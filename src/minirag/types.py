"""Core data types passed between pipeline stages."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A source document before chunking."""

    text: str
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A slice of a document, the unit that gets embedded and retrieved."""

    text: str
    source: str
    index: int = 0               # position within the source document
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        h = hashlib.sha1(f"{self.source}:{self.index}:{self.text}".encode()).hexdigest()
        return h[:16]


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk with a retrieval score (higher = more relevant)."""

    chunk: Chunk
    score: float


@dataclass
class Answer:
    """The result of a query: the generated text plus the evidence it rests on."""

    question: str
    text: str
    contexts: list[ScoredChunk] = field(default_factory=list)
    model: str = ""

    def citations(self) -> list[str]:
        seen: dict[str, None] = {}
        for sc in self.contexts:
            seen.setdefault(sc.chunk.source, None)
        return list(seen)
