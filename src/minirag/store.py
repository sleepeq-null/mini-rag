"""Vector store: holds chunk vectors and finds the nearest ones to a query.

Because every vector is L2-normalized, cosine similarity is just a dot product,
so a brute-force search is one matrix multiply. That is exact and plenty fast up
to ~100k chunks. Beyond that you would swap this for an ANN index (FAISS, hnswlib,
pgvector) behind the same interface; the rest of the pipeline would not change.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .types import Chunk, ScoredChunk


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def vectors(self) -> np.ndarray:
        return self._vectors

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors length mismatch")
        if vectors.shape[0] == 0:
            return
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
        self._chunks.extend(chunks)

    def search_indices(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        """Return (row_index, score) for the top-k chunks by cosine similarity."""
        if len(self) == 0:
            return []
        sims = self._vectors @ query_vec.astype(np.float32)
        k = min(k, len(self))
        idx = np.argpartition(-sims, k - 1)[:k]        # top-k, unordered
        idx = idx[np.argsort(-sims[idx])]              # then sort just those
        return [(int(i), float(sims[i])) for i in idx]

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[ScoredChunk]:
        """Return the top-k chunks by cosine similarity."""
        return [ScoredChunk(chunk=self._chunks[i], score=s) for i, s in self.search_indices(query_vec, k)]

    # ---- persistence ------------------------------------------------------ #
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._vectors)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self._chunks:
                fh.write(json.dumps({
                    "text": c.text, "source": c.source, "index": c.index, "metadata": c.metadata,
                }) + "\n")
        (directory / "meta.json").write_text(json.dumps({"dim": self.dim, "count": len(self)}), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        store = cls(dim=meta["dim"])
        store._vectors = np.load(directory / "vectors.npy").astype(np.float32)
        chunks = []
        for line in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                chunks.append(Chunk(text=d["text"], source=d["source"], index=d["index"], metadata=d.get("metadata", {})))
        store._chunks = chunks
        if store._vectors.shape[0] != len(store._chunks):
            raise ValueError("Corrupt index: vector/chunk count mismatch")
        return store
