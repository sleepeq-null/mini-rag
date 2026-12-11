# mini-rag

![Python](https://img.shields.io/badge/python-3.10+-3776ab)
[![Tests](https://github.com/sleepeq-null/mini-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/sleepeq-null/mini-rag/actions/workflows/tests.yml)
![Runs offline](https://img.shields.io/badge/runs_offline-no_API_keys-0e8a8f)
![License](https://img.shields.io/badge/license-MIT-444)

A small **Retrieval-Augmented Generation** engine — the architecture behind "chat with your documents" — that I built to actually understand how RAG works instead of just calling someone's API.

It runs the full pipeline every production system uses, but with **no API keys and no cloud calls**: a deterministic local embedder and an extractive answerer stand in for the paid pieces, so you can clone it and watch retrieval work in about ten seconds. When you want real semantic search and fluent answers, you swap in provider adapters and nothing else changes.

**▶ [Interactive explainer: how RAG works](docs/how-rag-works.html)** — a visual walkthrough with a live retrieval demo you can type into. Clone the repo and open the file in a browser. Start there if you want the concept before the code.

```bash
pip install -e .
minirag demo        # run the whole pipeline on a built-in corpus
minirag eval        # measure retrieval recall@k and answer coverage
```

## The idea in one paragraph

A language model only knows what it was trained on. It can't see your private docs or anything after its cutoff, and asked anyway, it'll often make something up that sounds right. RAG fixes that: at question time you find the most relevant passages from a knowledge base *you* control, drop them into the prompt, and tell the model to answer only from that text and cite it. The model stops being the source of facts and becomes the thing that reads them. That's the whole trick, and this repo is every piece of it.

## The pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.svg">
    <img alt="The mini-rag pipeline. Ingest, once per document: Documents to Chunk to Embed into a Vector store. Query, every question: Question to Embed to Search to Rerank (MMR) to Generate to a cited Answer, with the Search step pulling the nearest chunks from the vector store." src="docs/pipeline-light.svg" width="100%">
  </picture>
</p>

| Stage | What it does | Why it matters | Module |
|---|---|---|---|
| **Chunk** | Split docs into overlapping, sentence-aware passages | Chunk size is the main dial: too big blurs meaning, too small drops context | `chunking.py` |
| **Embed** | Map each chunk to a vector | Lets search match *meaning*, not keywords | `embeddings.py` |
| **Store** | Hold the vectors | Normalized vectors make cosine search one matrix multiply | `store.py` |
| **Retrieve + rerank** | Find nearest chunks, then MMR | MMR drops near-duplicates so context isn't three copies of one fact | `retriever.py` |
| **Generate** | "Answer only from this context, cite it, else say you don't know" | That one instruction is why RAG is trustworthy | `llm.py` |
| **Evaluate** | Measure retrieval recall@k + answer coverage | If retrieval misses, no prompt can save you — so measure it first | `evaluate.py` |

## What it looks like running

```text
$ minirag demo

Q: What is retrieval-augmented generation and why does it reduce hallucination?
  Retrieval-Augmented Generation (RAG) gives a language model access to external
  knowledge at query time. [1] RAG reduces hallucination because the model is
  grounded in retrieved evidence, and it lets you answer questions about private
  or up-to-date data without retraining the model. [1]
  sources: rag.md, reranking.md, attention.md

$ minirag eval
  6 cases | retrieval recall@k: 100% | answer keyword coverage: 88%
```

## Use it as a library

```python
from minirag import RagPipeline
from minirag.types import Document

pipe = RagPipeline()                      # offline defaults, no keys
pipe.ingest([Document(text=open("handbook.md").read(), source="handbook.md")])

answer = pipe.ask("What's the refund policy?", k=4)
print(answer.text)            # cited answer
print(answer.citations())     # ['handbook.md']
```

## Going from offline to production quality

The defaults (`HashingEmbedder`, `ExtractiveLLM`) exist so the thing runs and its tests pass with zero setup. They match words and pull sentences — they don't reason. When you want real semantic retrieval and real answers, swap the two providers and leave everything else alone:

```python
from minirag import RagPipeline
from minirag.embeddings import APIEmbedder     # OpenAI or Voyage embeddings
from minirag.llm import AnthropicLLM           # Claude for generation

pipe = RagPipeline(embedder=APIEmbedder(provider="openai"), llm=AnthropicLLM(model="claude-opus-5-5"))
```

```bash
pip install -e ".[providers]" anthropic      # then set OPENAI_API_KEY and ANTHROPIC_API_KEY

# use the same embedder for both steps: vectors from different embedders are not comparable
minirag ingest ./docs -i ./index --embedder openai
minirag ask "how does attention work?" -i ./index --embedder openai --llm anthropic
```

## Why I built it the way I did

- **Every stage is swappable.** The embedder, LLM, reranker, and store are all injected into `RagPipeline`. The same code runs the offline demo, API providers, or a FAISS/pgvector backend — you only change what you hand it.
- **Offline-first, on purpose.** The whole thing runs and tests with no network. CI stays fast, behaviour stays reproducible, and anyone can try it without an account.
- **I didn't hide the toy parts.** The local embedder is lexical, not semantic; the extractive answerer selects instead of reasons. The code says so, and the provider adapters are the honest upgrade path. I'd rather ship something I can explain than something that looks more impressive than it is.
- **Evaluation ships with it.** `recall@k` tells you whether retrieval even found the right source before you start blaming the model. Most RAG demos skip this; it's the part that makes RAG an engineering discipline.

## Develop

```bash
pip install -e ".[dev]"
pytest          # 23 tests, all offline
```

MIT licensed. Built by [sleepeq-null](https://github.com/sleepeq-null).
