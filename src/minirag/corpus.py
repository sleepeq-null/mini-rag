"""A tiny built-in corpus so `minirag demo` and the tests run with zero setup.

The passages are short, self-contained facts about how RAG and LLMs work — which
makes the demo double as documentation: you can ask the system about itself.
"""

SAMPLE_CORPUS: dict[str, str] = {
    "llm-basics.md": (
        "A large language model (LLM) is a neural network trained to predict the next "
        "token given the tokens before it. Text is first split into tokens — roughly "
        "word-pieces — by a tokenizer. The model turns each token into a vector, processes "
        "the sequence through many transformer layers, and outputs a probability "
        "distribution over the vocabulary for the next token. Generating text means sampling "
        "one token at a time and feeding it back in. Because the model only knows what was in "
        "its training data, it cannot answer questions about private documents or events after "
        "its training cutoff, and it may hallucinate — produce fluent text that is simply wrong."
    ),
    "attention.md": (
        "The transformer architecture relies on self-attention. Attention lets each token look "
        "at every other token in the sequence and decide which ones are relevant to it, so the "
        "model can relate words that are far apart. Multiple attention heads run in parallel, "
        "each learning a different kind of relationship. The context window is the maximum number "
        "of tokens the model can attend to at once; information outside the context window is "
        "invisible to the model for that request."
    ),
    "embeddings.md": (
        "An embedding model maps a piece of text to a fixed-length vector so that texts with "
        "similar meaning land close together in vector space. Similarity is measured with cosine "
        "similarity, the cosine of the angle between two vectors. Embeddings are what make "
        "semantic search possible: instead of matching keywords, you compare meaning. Retrieval "
        "finds the stored chunks whose embeddings are nearest to the embedding of the query."
    ),
    "rag.md": (
        "Retrieval-Augmented Generation (RAG) gives a language model access to external knowledge "
        "at query time. First the documents are split into chunks, each chunk is embedded, and the "
        "vectors are stored in a vector database. When a question arrives, it is embedded and the "
        "most similar chunks are retrieved and placed into the prompt as context. The model then "
        "answers using that context and cites its sources. RAG reduces hallucination because the "
        "model is grounded in retrieved evidence, and it lets you answer questions about private "
        "or up-to-date data without retraining the model."
    ),
    "chunking.md": (
        "Chunking is how documents are split for retrieval. Chunks that are too large mix several "
        "topics, which blurs their embedding and hurts retrieval precision. Chunks that are too "
        "small lose the surrounding context needed to answer. A common strategy is a few hundred "
        "tokens per chunk with some overlap between neighbouring chunks, so a fact that straddles a "
        "boundary is not lost. Good chunking is one of the highest-leverage things you can tune in a "
        "RAG system."
    ),
    "reranking.md": (
        "Top-k nearest-neighbour search often returns near-duplicate chunks that repeat the same "
        "fact. Maximal Marginal Relevance (MMR) reranks results to balance relevance to the query "
        "against diversity, so the context window is filled with complementary information rather "
        "than redundant passages. A cross-encoder reranker can further improve ordering by scoring "
        "each query-chunk pair directly, at higher cost than embedding similarity."
    ),
}
