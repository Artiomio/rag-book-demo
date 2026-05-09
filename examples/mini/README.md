# Mini Examples

Small, runnable examples for the core RAG building blocks.

These scripts are intentionally independent from `src/rag_demo`. They use
hard-coded sample inputs so you can inspect embeddings, similarity, and FAISS
search behavior in isolation before the full pipeline is implemented.

## Prerequisites

Install project dependencies with Poetry:

```bash
poetry install --with dev
```

The examples use the multilingual model
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## Run

```bash
poetry run python examples/mini/embeddings_demo.py
poetry run python examples/mini/similarity_demo.py
poetry run python examples/mini/faiss_demo.py
poetry run python examples/mini/embedding_benchmark.py
```

## What Each Example Shows

- `embeddings_demo.py`: computes embeddings for a few Russian sample sentences
  and prints vector dimensions plus a short preview.
- `similarity_demo.py`: computes pairwise cosine similarity between sample
  sentence embeddings and shows which sentences are closest.
- `faiss_demo.py`: builds a tiny in-memory FAISS index, runs a semantic search
  query, and prints the top matches with scores.
- `embedding_benchmark.py`: measures local embedding throughput and
  extrapolates indexing time for larger Russian corpora.
