"""Tests run fully offline: the hashing embedder and extractive LLM are deterministic."""

import os
import subprocess
import sys

import numpy as np
import pytest

from minirag import RagPipeline
from minirag.chunking import chunk_document, split_sentences
from minirag.corpus import SAMPLE_CORPUS
from minirag.embeddings import APIEmbedder, HashingEmbedder
from minirag.evaluate import EvalCase, evaluate
from minirag.llm import ExtractiveLLM, build_prompt
from minirag.store import VectorStore
from minirag.types import Chunk, Document


# --- chunking -------------------------------------------------------------- #

def test_split_sentences():
    s = split_sentences("First sentence. Second one!\n\nNew paragraph here.")
    assert s == ["First sentence.", "Second one!", "New paragraph here."]


def test_chunk_overlap_and_size():
    text = " ".join(f"word{i}." for i in range(200))  # 200 tiny sentences
    doc = Document(text=text, source="d.txt")
    chunks = chunk_document(doc, chunk_words=40, overlap_words=10)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 60  # budget + the overlap carry, with slack
    assert [c.index for c in chunks] == list(range(len(chunks)))  # indices are sequential


def test_long_sentence_is_force_split():
    doc = Document(text="x " * 300, source="d.txt")  # one 300-word "sentence"
    chunks = chunk_document(doc, chunk_words=50, overlap_words=10)
    assert len(chunks) >= 6


def test_chunk_validates_params():
    with pytest.raises(ValueError):
        chunk_document(Document(text="hi.", source="s"), chunk_words=10, overlap_words=10)


# --- embeddings ------------------------------------------------------------ #

def test_embeddings_normalized_and_deterministic():
    emb = HashingEmbedder(dim=256)
    v = emb.embed(["hello world", "hello world"])
    assert v.shape == (2, 256)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(v[0], v[1])  # deterministic


def test_similar_text_scores_higher_than_unrelated():
    emb = HashingEmbedder(dim=512)
    q = emb.embed(["cosine similarity between embedding vectors"])[0]
    related = emb.embed(["embeddings are compared with cosine similarity"])[0]
    unrelated = emb.embed(["the weather in Paris was cold today"])[0]
    assert float(related @ q) > float(unrelated @ q)


@pytest.mark.parametrize("hash_seed", ["1", "2"])
def test_embeddings_are_stable_across_processes(hash_seed):
    # `minirag ingest` and `minirag ask` are separate processes, so vectors must match between them.
    code = "from minirag.embeddings import HashingEmbedder as H; print(H(dim=64).embed(['hello world'])[0].tolist())"
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    here = HashingEmbedder(dim=64).embed(["hello world"])[0].tolist()
    assert out.strip() == str(here)


def test_api_embedder_defaults_match_provider():
    openai = APIEmbedder(provider="openai", api_key="test")
    voyage = APIEmbedder(provider="voyage", api_key="test")
    assert (openai.model, openai.dim) == ("text-embedding-3-small", 1536)
    assert (voyage.model, voyage.dim) == ("voyage-4", 1024)


def test_api_embedder_custom_model_needs_dim():
    with pytest.raises(ValueError):
        APIEmbedder(model="text-embedding-3-large", api_key="test")
    assert APIEmbedder(model="text-embedding-3-large", dim=3072, api_key="test").dim == 3072


@pytest.mark.parametrize("seed", range(5))
def test_question_filler_words_do_not_drown_the_topic(seed):
    pipe = RagPipeline(embedder=HashingEmbedder(seed=seed))
    pipe.ingest_texts(SAMPLE_CORPUS)
    sources = [sc.chunk.source for sc in pipe.retriever.retrieve("What does MMR do?", k=3)]
    assert "reranking.md" in sources


# --- store ----------------------------------------------------------------- #

def test_store_search_and_persistence(tmp_path):
    emb = HashingEmbedder(dim=128)
    chunks = [Chunk(text=t, source="s", index=i) for i, t in enumerate(["alpha beta", "gamma delta", "beta alpha"])]
    store = VectorStore(dim=128)
    store.add(chunks, emb.embed([c.text for c in chunks]))
    hits = store.search(emb.embed(["alpha beta"])[0], k=2)
    assert hits[0].chunk.text in ("alpha beta", "beta alpha")
    assert hits[0].score >= hits[1].score

    store.save(tmp_path / "idx")
    reloaded = VectorStore.load(tmp_path / "idx")
    assert len(reloaded) == 3
    np.testing.assert_allclose(reloaded.vectors, store.vectors, atol=1e-6)


def test_store_dim_mismatch_rejected():
    store = VectorStore(dim=10)
    with pytest.raises(ValueError):
        store.add([Chunk(text="x", source="s")], np.zeros((1, 8), dtype=np.float32))


# --- retrieval + MMR ------------------------------------------------------- #

def test_mmr_reduces_redundancy():
    # three identical chunks + one distinct; MMR should surface the distinct one.
    emb = HashingEmbedder(dim=256)
    texts = ["cats are great pets", "cats are great pets", "cats are great pets", "dogs love to run outside"]
    pipe = RagPipeline(embedder=emb, use_mmr=True, mmr_lambda=0.5)
    pipe.store.add([Chunk(text=t, source=f"s{i}", index=i) for i, t in enumerate(texts)],
                   emb.embed(texts))
    got = pipe.retriever.retrieve("tell me about cats and dogs", k=2)
    sources = {sc.chunk.text for sc in got}
    assert "dogs love to run outside" in sources  # diversity pulled in the distinct chunk


def test_mmr_off_returns_pure_relevance():
    emb = HashingEmbedder(dim=256)
    texts = ["cats are great pets", "cats are great pets", "dogs love to run outside"]
    pipe = RagPipeline(embedder=emb, use_mmr=False)
    pipe.store.add([Chunk(text=t, source=f"s{i}", index=i) for i, t in enumerate(texts)], emb.embed(texts))
    got = pipe.retriever.retrieve("cats", k=2)
    assert all("cats" in sc.chunk.text for sc in got)


# --- extractive LLM + prompt ---------------------------------------------- #

def test_extractive_llm_cites_and_refuses():
    contexts_prompt = build_prompt("what is a token", [
        type("SC", (), {"chunk": Chunk(text="A tokenizer splits text into tokens.", source="a.md", index=0), "score": 1.0})(),
    ])
    out = ExtractiveLLM().generate("sys", contexts_prompt)
    assert "token" in out.lower() and "[1]" in out

    empty = build_prompt("unrelated question about volcanoes", [
        type("SC", (), {"chunk": Chunk(text="Bananas are yellow.", source="b.md", index=0), "score": 1.0})(),
    ])
    assert "don't know" in ExtractiveLLM().generate("sys", empty).lower()


# --- full pipeline + eval -------------------------------------------------- #

def test_end_to_end_pipeline_answers_from_corpus():
    pipe = RagPipeline()
    n = pipe.ingest([Document(text=t, source=s) for s, t in SAMPLE_CORPUS.items()])
    assert n >= len(SAMPLE_CORPUS)  # at least one chunk per document
    answer = pipe.ask("What is retrieval-augmented generation?", k=3)
    assert "rag.md" in answer.citations()
    assert "[1]" in answer.text


def test_pipeline_save_load_roundtrip(tmp_path):
    pipe = RagPipeline()
    pipe.ingest([Document(text=t, source=s) for s, t in SAMPLE_CORPUS.items()])
    pipe.save(tmp_path / "idx")
    reloaded = RagPipeline.load(tmp_path / "idx")
    a1 = pipe.ask("what does MMR do?", k=3)
    a2 = reloaded.ask("what does MMR do?", k=3)
    assert [c.chunk.id for c in a1.contexts] == [c.chunk.id for c in a2.contexts]


def test_evaluation_on_corpus():
    pipe = RagPipeline()
    pipe.ingest([Document(text=t, source=s) for s, t in SAMPLE_CORPUS.items()])
    cases = [
        EvalCase("What is retrieval-augmented generation?", "rag.md", ["retrieval"]),
        EvalCase("What is self-attention?", "attention.md", ["attention"]),
        EvalCase("How is embedding similarity measured?", "embeddings.md", ["cosine"]),
    ]
    report = evaluate(pipe, cases, k=3)
    assert report.recall_at_k >= 0.66   # retrieval finds the right doc most of the time
    assert report.keyword_coverage >= 0.66
