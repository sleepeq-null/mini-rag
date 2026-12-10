"""Chunking: split documents into overlapping, retrievable pieces.

Chunk size is the central RAG trade-off. Too large and a chunk mixes several
ideas, so the embedding is blurry and retrieval is noisy. Too small and a chunk
loses the context needed to answer. Overlap keeps a sentence that straddles a
boundary from being lost to both chunks.

This splitter is word-based (a word approximates ~1.3 tokens) and respects
paragraph and sentence boundaries where it can, so chunks start and end at
natural breaks instead of mid-sentence.
"""

from __future__ import annotations

import re

from .types import Chunk, Document

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_PARAGRAPH = re.compile(r"\n\s*\n")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in _PARAGRAPH.split(text.strip()):
        para = para.strip()
        if not para:
            continue
        parts = _SENTENCE.split(para)
        out.extend(p.strip() for p in parts if p.strip())
    return out


def chunk_document(
    doc: Document,
    chunk_words: int = 120,
    overlap_words: int = 30,
) -> list[Chunk]:
    """Split one document into overlapping chunks, breaking on sentence boundaries."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    sentences = split_sentences(doc.text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        text = " ".join(current).strip()
        if text:
            chunks.append(Chunk(text=text, source=doc.source, index=len(chunks), metadata=dict(doc.metadata)))

    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        # A single very long sentence is force-split so no chunk blows past the budget.
        if len(words) > chunk_words:
            flush()
            current, current_len = [], 0
            for i in range(0, len(words), chunk_words - overlap_words):
                piece = " ".join(words[i : i + chunk_words])
                chunks.append(Chunk(text=piece, source=doc.source, index=len(chunks), metadata=dict(doc.metadata)))
            continue
        if current_len + len(words) > chunk_words:
            flush()
            # carry the tail of the previous chunk forward as overlap
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                plen = len(prev.split())
                if carry_len + plen > overlap_words:
                    break
                carry.insert(0, prev)
                carry_len += plen
            current = carry
            current_len = carry_len
        current.append(sentence)
        current_len += len(words)

    flush()
    return chunks


def chunk_documents(docs: list[Document], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, **kwargs))
    return out
