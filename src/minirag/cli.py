"""minirag command line: ingest documents, ask questions, evaluate, or run a demo."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .corpus import SAMPLE_CORPUS
from .embeddings import APIEmbedder, HashingEmbedder
from .evaluate import EvalCase, evaluate
from .llm import AnthropicLLM, ExtractiveLLM, OpenAILLM
from .pipeline import RagPipeline
from .types import Document

app = typer.Typer(add_completion=False, no_args_is_help=True, help="A small, readable RAG engine that runs offline.")
console = Console()

DEFAULT_INDEX = Path(".minirag_index")
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".py", ".json", ".csv", ".log"}


def _build_embedder(provider: str):
    if provider == "hashing":
        return HashingEmbedder()
    if provider in ("openai", "voyage"):
        return APIEmbedder(provider=provider)
    raise typer.BadParameter("embedder must be hashing, openai, or voyage")


def _build_llm(provider: str):
    if provider == "extractive":
        return ExtractiveLLM()
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "openai":
        return OpenAILLM()
    raise typer.BadParameter("llm must be extractive, anthropic, or openai")


def _load_documents(paths: list[Path]) -> list[Document]:
    docs: list[Document] = []
    for path in paths:
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        for f in files:
            if f.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                docs.append(Document(text=f.read_text(encoding="utf-8", errors="replace"), source=f.name))
            except OSError as e:
                console.print(f"[yellow]Skipped {f}: {e}[/]")
    return docs


@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(help="Files or folders of text to index")],
    index: Annotated[Path, typer.Option("--index", "-i")] = DEFAULT_INDEX,
    embedder: Annotated[str, typer.Option(help="hashing (offline) | openai | voyage")] = "hashing",
    chunk_words: Annotated[int, typer.Option()] = 120,
    overlap_words: Annotated[int, typer.Option()] = 30,
) -> None:
    """Chunk, embed and store documents into a saved index."""
    docs = _load_documents(paths)
    if not docs:
        console.print("[red]No readable text files found.[/]")
        raise typer.Exit(1)
    pipe = RagPipeline(embedder=_build_embedder(embedder), chunk_words=chunk_words, overlap_words=overlap_words)
    n = pipe.ingest(docs)
    pipe.save(index)
    console.print(f"[green]Indexed[/] {len(docs)} document(s) -> {n} chunks, saved to {index}")


@app.command()
def ask(
    question: Annotated[str, typer.Argument()],
    index: Annotated[Path, typer.Option("--index", "-i")] = DEFAULT_INDEX,
    k: Annotated[int, typer.Option("-k", help="How many chunks to retrieve")] = 4,
    embedder: Annotated[str, typer.Option()] = "hashing",
    llm: Annotated[str, typer.Option(help="extractive (offline) | anthropic | openai")] = "extractive",
    show_context: Annotated[bool, typer.Option("--show-context")] = False,
) -> None:
    """Answer a question from the index, with citations."""
    if not (index / "meta.json").exists():
        console.print(f"[red]No index at {index}.[/] Run [bold]minirag ingest[/] or [bold]minirag demo[/] first.")
        raise typer.Exit(1)
    pipe = RagPipeline.load(index, embedder=_build_embedder(embedder), llm=_build_llm(llm))
    answer = pipe.ask(question, k=k)
    console.print(Panel(answer.text, title="Answer", border_style="green"))
    console.print(f"[dim]model: {answer.model} · sources: {', '.join(answer.citations()) or 'none'}[/]")
    if show_context:
        for i, sc in enumerate(answer.contexts, 1):
            console.print(f"\n[cyan][{i}] {sc.chunk.source}[/] [dim](score {sc.score:.3f})[/]\n{sc.chunk.text}")


@app.command()
def demo(
    llm: Annotated[str, typer.Option(help="extractive (offline) | anthropic | openai")] = "extractive",
    question: Annotated[Optional[str], typer.Option("-q")] = None,
) -> None:
    """Run the full pipeline end-to-end on a built-in corpus about how RAG works."""
    pipe = RagPipeline(llm=_build_llm(llm))
    n = pipe.ingest([Document(text=t, source=s) for s, t in SAMPLE_CORPUS.items()])
    console.print(f"[dim]Indexed the built-in corpus: {len(SAMPLE_CORPUS)} docs -> {n} chunks[/]\n")
    questions = [question] if question else [
        "What is retrieval-augmented generation and why does it reduce hallucination?",
        "Why does chunk size matter?",
        "What does MMR do?",
    ]
    for q in questions:
        answer = pipe.ask(q, k=3)
        console.print(Panel(answer.text, title=f"Q: {q}", border_style="green"))
        console.print(f"[dim]sources: {', '.join(answer.citations())}[/]\n")


@app.command("eval")
def run_eval(
    llm: Annotated[str, typer.Option()] = "extractive",
) -> None:
    """Evaluate retrieval and answers on the built-in corpus (recall@k + keyword coverage)."""
    pipe = RagPipeline(llm=_build_llm(llm))
    pipe.ingest([Document(text=t, source=s) for s, t in SAMPLE_CORPUS.items()])
    cases = [
        EvalCase("What is retrieval-augmented generation?", "rag.md", ["retrieval", "context"]),
        EvalCase("How is text split into tokens?", "llm-basics.md", ["token"]),
        EvalCase("What is self-attention?", "attention.md", ["attention"]),
        EvalCase("How is similarity between embeddings measured?", "embeddings.md", ["cosine"]),
        EvalCase("Why does chunk size matter?", "chunking.md", ["chunk"]),
        EvalCase("What problem does MMR solve?", "reranking.md", ["mmr", "diversity"]),
    ]
    report = evaluate(pipe, cases, k=3)
    t = Table("Question", "Retrieved top-1", "Hit", "Keywords missing")
    for row in report.details:
        t.add_row(row["question"][:40], row["retrieved"][0] if row["retrieved"] else "-",
                  "yes" if row.get("retrieval_hit") else "no", ", ".join(row.get("keywords_missing", [])) or "-")
    console.print(t)
    console.print(Panel(report.summary(), border_style="cyan"))


@app.command()
def version() -> None:
    console.print(__version__)
