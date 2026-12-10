# mini-rag

A small, readable **Retrieval-Augmented Generation** engine — the architecture behind "chat with your documents" — built to be understood, run, and tested with **zero API keys**.

It implements the full RAG pipeline that production systems use, with every stage as a small, swappable component. The default build runs entirely offline (a deterministic local embedder and an extractive answerer), so you can clone it and watch retrieval work in seconds; real provider adapters drop in for quality.

```bash
pip install -e .
minirag demo                     # run the whole pipeline on a built-in corpus
minirag eval                     # measure retrieval recall@k and answer coverage
```

## How it works

RAG exists because a language model only knows its training data: it can't see your private documents or anything after its cutoff, and asked anyway, it may **hallucinate** a confident wrong answer. RAG fixes this by retrieving relevant text at query time and making the model answer *from that evidence*, with citations.

```
INGEST (once):   documents ──▶ chunk ──▶ embed ──▶ vector store
QUERY (each ask): question ──▶ embed ──▶ search ──▶ MMR rerank ──▶ prompt ──▶ LLM ──▶ cited answer
```

| Stage | What happens | Module |
|---|---|---|
| **Chunk** | Split documents into overlapping, sentence-aware pieces. Chunk size is the key trade-off: too big blurs the embedding, too small loses context. | `chunking.py` |
| **Embed** | Map each chunk to a vector so similar meanings sit close together. | `embeddings.py` |
| **Store** | Hold the vectors; because they're normalized, cosine search is one matrix multiply. | `store.py` |
| **Retrieve + rerank** | Find the nearest chunks to the question, then use **MMR** to drop near-duplicates and diversify context. | `retriever.py` |
| **Generate** | Put the retrieved chunks in a prompt that says "answer only from this context, cite sources, say you don't know otherwise", and call the model. | `llm.py` |
| **Evaluate** | Measure retrieval `recall@k` and answer keyword coverage — the discipline that separates a RAG system from a RAG demo. | `evaluate.py` |

The grounding instruction in `llm.py` ("answer only from the context; otherwise say you don't know") is the core of why RAG is trustworthy — it's the main defence against hallucination.

## Use it as a library

```python
from minirag import RagPipeline
from minirag.types import Document

pipe = RagPipeline()                      # offline defaults
pipe.ingest([Document(text=open("handbook.md").read(), source="handbook.md")])

answer = pipe.ask("What is the refund policy?", k=4)
print(answer.text)            # cited answer
print(answer.citations())     # ['handbook.md']
```

## Use it from the CLI

```bash
minirag ingest ./docs -i ./index           # build an index from a folder
minirag ask "how does attention work?" -i ./index --show-context
minirag demo -q "why does chunk size matter?"
```

## Going from offline to production quality

Everything above runs with no keys using `HashingEmbedder` (lexical hashing — matches shared words and word-pieces) and `ExtractiveLLM` (selects the best sentences from context). Those make the system runnable and testable, but they don't *reason*. Swap in real providers for semantic retrieval and fluent answers, with no other changes:

```python
from minirag import RagPipeline
from minirag.embeddings import APIEmbedder     # OpenAI or Voyage embeddings
from minirag.llm import AnthropicLLM           # Claude for generation

pipe = RagPipeline(embedder=APIEmbedder(provider="openai"), llm=AnthropicLLM(model="claude-opus-5-5"))
```

```bash
minirag ask "..." --embedder openai --llm anthropic
```

## Design choices worth noting

- **Separation of concerns.** Each stage is injected into `RagPipeline`, so the embedder, LLM, reranker, and store swap independently — the same interface scales from the offline demo to API providers to a FAISS/pgvector backend.
- **Offline-first and deterministic.** The whole thing runs and its tests pass with no network, which keeps CI fast and the behaviour reproducible.
- **Honest about the toy parts.** The hashing embedder is lexical, not semantic; the extractive LLM selects rather than reasons. The code and this README say so, and the provider adapters are the upgrade path.
- **Evaluation is built in.** `recall@k` tells you whether retrieval even found the right source before you blame the model.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
