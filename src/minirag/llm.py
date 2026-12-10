"""Generation: turn the retrieved context plus the question into a grounded answer.

The RAG prompt is deliberately strict: answer ONLY from the context, cite sources,
and say "I don't know" when the context does not contain the answer. That last
instruction is what makes RAG trustworthy — it is the main defence against the
model inventing a confident but wrong answer (hallucination).

Three implementations, one interface:

* `ExtractiveLLM` (default) is offline and deterministic. It does not call a model;
  it selects the sentences from the retrieved context that best match the question
  and returns them with citations. This proves the retrieval half of the system and
  makes the whole pipeline runnable and testable with no API key — but it extracts,
  it does not paraphrase or reason.
* `AnthropicLLM` calls Claude for real, fluent, reasoned answers.
* `OpenAILLM` calls any OpenAI-compatible chat endpoint.
"""

from __future__ import annotations

import os
import re
from typing import Protocol, runtime_checkable

from .types import ScoredChunk

RAG_SYSTEM = (
    "You are a careful assistant. Answer the user's question using ONLY the numbered "
    "context passages provided. Cite the passages you use with their bracketed numbers, "
    "like [1] or [2]. If the context does not contain the answer, say you don't know "
    "rather than guessing. Be concise."
)

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "on", "with",
    "as", "at", "by", "it", "this", "that", "be", "was", "were", "what", "which", "how",
    "does", "do", "did", "can", "will", "from", "into", "about", "who", "whom", "why", "when",
}


def build_prompt(question: str, contexts: list[ScoredChunk]) -> str:
    """Render the retrieved chunks and the question into a single user prompt."""
    blocks = []
    for i, sc in enumerate(contexts, 1):
        blocks.append(f"[{i}] (source: {sc.chunk.source})\n{sc.chunk.text}")
    context = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    return f"Context passages:\n\n{context}\n\nQuestion: {question}\n\nAnswer (cite sources):"


@runtime_checkable
class LLM(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str:
        ...


def _stem(word: str) -> str:
    """A tiny conservative stemmer so 'token'/'tokens' and 'embed'/'embedding' match."""
    for suffix in ("'s", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _content_words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


class ExtractiveLLM:
    """Offline, deterministic answerer. Selects the context sentences most relevant
    to the question and returns them with citations. No model call, no network."""

    name = "extractive-offline"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, system: str, prompt: str) -> str:
        question, contexts = _parse_prompt(prompt)
        q_words = _content_words(question)
        if not q_words:
            return "I don't know — the question has no searchable terms."

        scored: list[tuple[float, int, str]] = []
        for cite, text in contexts:
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                sentence = sentence.strip()
                if len(sentence) < 15:
                    continue
                overlap = len(q_words & _content_words(sentence))
                if overlap:
                    scored.append((overlap, cite, sentence))
        if not scored:
            return "I don't know — the retrieved context does not answer this question."

        scored.sort(key=lambda t: (-t[0], t[1]))
        picked, seen = [], set()
        for _, cite, sentence in scored:
            if sentence in seen:
                continue
            seen.add(sentence)
            picked.append(f"{sentence} [{cite}]")
            if len(picked) >= self.max_sentences:
                break
        return " ".join(picked)


def _parse_prompt(prompt: str) -> tuple[str, list[tuple[int, str]]]:
    """Recover the question and numbered context passages from a built prompt."""
    q_match = re.search(r"Question:\s*(.+?)\n\nAnswer", prompt, re.S)
    question = q_match.group(1).strip() if q_match else prompt
    contexts: list[tuple[int, str]] = []
    for m in re.finditer(r"\[(\d+)\] \(source:[^\n]*\)\n(.*?)(?=\n\n\[\d+\]|\n\nQuestion:)", prompt, re.S):
        contexts.append((int(m.group(1)), m.group(2).strip()))
    return question, contexts


class AnthropicLLM:
    """Generates answers with Claude. Requires the `anthropic` package and ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-opus-5-5", max_tokens: int = 1024) -> None:
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("pip install anthropic to use AnthropicLLM") from e
        self._client = anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY / profile
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}"

    def generate(self, system: str, prompt: str) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class OpenAILLM:
    """Generates answers with any OpenAI-compatible chat endpoint. Requires httpx."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None, base_url: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.name = f"openai:{model}"
        if not self.api_key:
            raise RuntimeError("Set OPENAI_API_KEY to use OpenAILLM")

    def generate(self, system: str, prompt: str) -> str:
        import httpx

        r = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ]},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
