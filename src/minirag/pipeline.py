"""The RAG pipeline: wires the stages together for ingest and query.

    ingest:  documents -> chunk -> embed -> store
    ask:     question -> retrieve -> build prompt -> generate -> cited answer

Each stage is injected, so you can swap the embedder, the LLM, MMR on/off, or the
whole vector store without touching this orchestration.
"""

from __future__ import annotations

from pathlib import Path

from .chunking import chunk_documents
from .embeddings import Embedder, HashingEmbedder
from .llm import LLM, RAG_SYSTEM, ExtractiveLLM, build_prompt
from .retriever import Retriever
from .store import VectorStore
from .types import Answer, Document


class RagPipeline:
    def __init__(
        self,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
        store: VectorStore | None = None,
        chunk_words: int = 120,
        overlap_words: int = 30,
        use_mmr: bool = True,
        mmr_lambda: float = 0.6,
    ) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.llm = llm or ExtractiveLLM()
        self.store = store or VectorStore(dim=self.embedder.dim)
        if self.store.dim != self.embedder.dim:
            raise ValueError(f"store dim {self.store.dim} != embedder dim {self.embedder.dim}")
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.retriever = Retriever(self.store, self.embedder, use_mmr=use_mmr, mmr_lambda=mmr_lambda)

    # ---- ingest ----------------------------------------------------------- #
    def ingest(self, docs: list[Document], batch_size: int = 128) -> int:
        """Chunk, embed and store documents. Returns the number of chunks added."""
        chunks = chunk_documents(docs, chunk_words=self.chunk_words, overlap_words=self.overlap_words)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vecs = self.embedder.embed([c.text for c in batch])
            self.store.add(batch, vecs)
        return len(chunks)

    def ingest_texts(self, texts: dict[str, str]) -> int:
        """Convenience: ingest {source_name: text}."""
        return self.ingest([Document(text=t, source=s) for s, t in texts.items()])

    # ---- query ------------------------------------------------------------ #
    def ask(self, question: str, k: int = 4, fetch_k: int = 20) -> Answer:
        contexts = self.retriever.retrieve(question, k=k, fetch_k=fetch_k)
        prompt = build_prompt(question, contexts)
        text = self.llm.generate(RAG_SYSTEM, prompt)
        return Answer(question=question, text=text, contexts=contexts, model=self.llm.name)

    # ---- persistence ------------------------------------------------------ #
    def save(self, directory: str | Path) -> None:
        self.store.save(directory)

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder | None = None, llm: LLM | None = None, **kwargs) -> "RagPipeline":
        store = VectorStore.load(directory)
        embedder = embedder or HashingEmbedder(dim=store.dim)
        if embedder.dim != store.dim:
            raise ValueError(f"embedder dim {embedder.dim} != saved index dim {store.dim}")
        return cls(embedder=embedder, llm=llm, store=store, **kwargs)
