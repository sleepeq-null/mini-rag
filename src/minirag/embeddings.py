"""Embeddings: turn text into vectors so that similar meanings sit close together.

An embedding model maps text to a point in high-dimensional space. Retrieval is
then just geometry: the chunks nearest the question vector are the most relevant.

Two implementations:

* `HashingEmbedder` (default) is offline and deterministic. It uses the hashing
  trick over word and character n-grams, with sublinear term weighting, and
  L2-normalizes the result. It captures lexical and sub-word overlap — enough to
  demonstrate and test the full pipeline with zero dependencies or API calls. It
  is NOT a trained semantic model: it matches shared words and word-pieces, not
  paraphrases with no words in common.
* `APIEmbedder` calls a real embedding service (OpenAI-compatible or Voyage) for
  production-quality semantic vectors. Same interface, so nothing else changes.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol, runtime_checkable

import numpy as np

from .stopwords import STOPWORDS

_TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array of L2-normalized vectors."""
        ...


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic, offline embedder using the hashing trick on words + char n-grams."""

    def __init__(self, dim: int = 512, char_ngrams: tuple[int, int] = (3, 5), seed: int = 0) -> None:
        self.dim = dim
        self.char_ngrams = char_ngrams
        self.seed = seed

    def _features(self, text: str) -> dict[str, float]:
        text = text.lower()
        # without this, "what does X do" matches on "what does do" as strongly as on X
        words = [w for w in _TOKEN.findall(text) if w not in STOPWORDS]
        counts: dict[str, int] = {}
        for w in words:
            counts[f"w:{w}"] = counts.get(f"w:{w}", 0) + 1
        lo, hi = self.char_ngrams
        for w in words:
            padded = f"#{w}#"
            for n in range(lo, hi + 1):
                for i in range(len(padded) - n + 1):
                    g = padded[i : i + n]
                    counts[f"c:{g}"] = counts.get(f"c:{g}", 0) + 1
        # sublinear term weighting dampens very frequent features
        return {k: 1.0 + math.log(v) for k, v in counts.items()}

    def _bucket(self, feature: str) -> tuple[int, float]:
        # Not the built-in hash(): Python salts it per process, so an index saved by one
        # run could not be searched by the next.
        digest = hashlib.blake2b(f"{self.seed}:{feature}".encode("utf-8"), digest_size=4).digest()
        h = int.from_bytes(digest, "big")
        bucket = h % self.dim
        sign = 1.0 if (h >> 31) & 1 else -1.0  # signed hashing reduces collisions
        return bucket, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text).items():
                bucket, sign = self._bucket(feature)
                out[row, bucket] += sign * weight
        return _l2_normalize(out)


# provider -> (default model, its vector size)
_API_DEFAULTS = {
    "openai": ("text-embedding-3-small", 1536),
    "voyage": ("voyage-4", 1024),
}


class APIEmbedder:
    """Calls a real embedding API. OpenAI-compatible by default; also supports Voyage.

    Set OPENAI_API_KEY (or VOYAGE_API_KEY with provider="voyage"). Requires httpx.
    Each provider has a default model; if you pass your own `model`, pass its `dim` too.
    """

    def __init__(
        self,
        model: str | None = None,
        dim: int | None = None,
        provider: str = "openai",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        if provider not in _API_DEFAULTS:
            raise ValueError(f"unknown provider '{provider}', expected one of {sorted(_API_DEFAULTS)}")
        default_model, default_dim = _API_DEFAULTS[provider]
        if model not in (None, default_model) and dim is None:
            raise ValueError(f"pass dim= along with model='{model}' so the store is sized correctly")
        self.model = model or default_model
        self.dim = dim or default_dim
        self.provider = provider
        self.api_key = api_key or os.environ.get("VOYAGE_API_KEY" if provider == "voyage" else "OPENAI_API_KEY", "")
        self.base_url = base_url or (
            "https://api.voyageai.com/v1" if provider == "voyage" else "https://api.openai.com/v1"
        )
        if not self.api_key:
            raise RuntimeError(f"No API key for provider '{provider}'. Set the key, or use HashingEmbedder offline.")

    def embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        payload = {"model": self.model, "input": texts}
        if self.provider == "voyage":
            payload["input_type"] = "document"
        r = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=60,
        )
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        vecs = np.array([d["embedding"] for d in data], dtype=np.float32)
        return _l2_normalize(vecs)
