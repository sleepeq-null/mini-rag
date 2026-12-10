"""Evaluation: the part teams most often skip, and the one that makes RAG a
discipline instead of a demo.

Two complementary metrics, each answering a different question:

* Retrieval `recall@k` — did the right source make it into the top-k chunks?
  If retrieval misses, no amount of prompting can save the answer. This is the
  first thing to measure and the first thing to fix.
* Answer `keyword_coverage` — does the generated answer contain the facts we
  expect? A cheap, deterministic proxy for correctness that needs no judge model.
  (In production you would add an LLM-as-judge for faithfulness and relevance.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .pipeline import RagPipeline

_WORD = re.compile(r"[a-z0-9]+")


@dataclass
class EvalCase:
    question: str
    expected_source: str | None = None       # which document should be retrieved
    expected_keywords: list[str] | None = None  # facts the answer should contain


@dataclass
class EvalReport:
    n: int
    recall_at_k: float
    keyword_coverage: float
    details: list[dict]

    def summary(self) -> str:
        return (f"{self.n} cases | retrieval recall@k: {self.recall_at_k:.0%} | "
                f"answer keyword coverage: {self.keyword_coverage:.0%}")


def evaluate(pipeline: RagPipeline, cases: list[EvalCase], k: int = 4) -> EvalReport:
    recall_hits = recall_total = 0
    kw_hits = kw_total = 0
    details = []
    for case in cases:
        answer = pipeline.ask(case.question, k=k)
        sources = [sc.chunk.source for sc in answer.contexts]
        row: dict = {"question": case.question, "retrieved": sources}

        if case.expected_source is not None:
            recall_total += 1
            hit = case.expected_source in sources
            recall_hits += int(hit)
            row["retrieval_hit"] = hit

        if case.expected_keywords:
            got = set(_WORD.findall(answer.text.lower()))
            found = [kw for kw in case.expected_keywords if all(w in got for w in _WORD.findall(kw.lower()))]
            kw_total += len(case.expected_keywords)
            kw_hits += len(found)
            row["keywords_found"] = found
            row["keywords_missing"] = [kw for kw in case.expected_keywords if kw not in found]
        details.append(row)

    return EvalReport(
        n=len(cases),
        recall_at_k=(recall_hits / recall_total) if recall_total else 0.0,
        keyword_coverage=(kw_hits / kw_total) if kw_total else 0.0,
        details=details,
    )
