"""Retrieval and reranking.

Top-k nearest neighbours often return near-duplicates: five chunks that all say
the same thing waste the context window and starve the model of other facts.
Maximal Marginal Relevance (MMR) fixes that by selecting chunks that are both
relevant to the query AND different from what is already selected:

    score = lambda * sim(chunk, query) - (1 - lambda) * max sim(chunk, selected)

lambda=1 is pure relevance; lambda=0 is pure diversity. ~0.5-0.7 is a good default.
"""

from __future__ import annotations

import numpy as np

from .embeddings import Embedder
from .store import VectorStore
from .types import ScoredChunk


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, use_mmr: bool = True, mmr_lambda: float = 0.6) -> None:
        self.store = store
        self.embedder = embedder
        self.use_mmr = use_mmr
        self.mmr_lambda = mmr_lambda

    def retrieve(self, query: str, k: int = 4, fetch_k: int = 20) -> list[ScoredChunk]:
        if len(self.store) == 0:
            return []
        query_vec = self.embedder.embed([query])[0]
        if not self.use_mmr:
            return self.store.search(query_vec, k=k)

        # Over-fetch by relevance, then diversify with MMR.
        hits = self.store.search_indices(query_vec, k=min(fetch_k, len(self.store)))
        pool = [ScoredChunk(chunk=self.store.chunks[i], score=s) for i, s in hits]
        pool_vecs = self.store.vectors[[i for i, _ in hits]].astype(np.float32)
        return _mmr(query_vec, pool, pool_vecs, k=k, lam=self.mmr_lambda)


def _mmr(query_vec: np.ndarray, pool: list[ScoredChunk], pool_vecs: np.ndarray, k: int, lam: float) -> list[ScoredChunk]:
    k = min(k, len(pool))
    relevance = pool_vecs @ query_vec
    selected: list[int] = []
    candidates = list(range(len(pool)))
    while candidates and len(selected) < k:
        best, best_score = None, -np.inf
        for c in candidates:
            if not selected:
                score = relevance[c]
            else:
                redundancy = max(float(pool_vecs[c] @ pool_vecs[s]) for s in selected)
                score = lam * relevance[c] - (1 - lam) * redundancy
            if score > best_score:
                best, best_score = c, score
        selected.append(best)
        candidates.remove(best)
    return [ScoredChunk(chunk=pool[i].chunk, score=float(relevance[i])) for i in selected]
