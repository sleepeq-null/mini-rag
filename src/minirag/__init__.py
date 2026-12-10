"""minirag: a small, readable, production-shaped Retrieval-Augmented Generation engine.

The pipeline is the same one every RAG system uses:

    documents -> chunk -> embed -> store            (ingest, done once)
    question  -> embed -> search -> rerank -> prompt -> LLM -> cited answer   (query)

Every stage is a small, swappable component. It runs fully offline with a
deterministic local embedder and an extractive "LLM", so you can read, test and
run the whole thing with no API keys; real provider adapters drop in for quality.
"""

from .pipeline import RagPipeline
from .types import Answer, Chunk, Document, ScoredChunk

__version__ = "0.1.0"
__all__ = ["RagPipeline", "Document", "Chunk", "ScoredChunk", "Answer"]
