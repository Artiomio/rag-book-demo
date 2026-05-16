# rag-book-demo

Small portfolio-grade Python RAG demo over a public-domain Russian book.

## Goal

This project is intended as a job-application demo for AI Engineer / LLM-RAG roles. The scope is intentionally small and inspectable:

- local document ingestion
- simple chunking
- local embeddings via `sentence-transformers`
- local vector search
- shared RAG pipeline
- CLI, Tkinter GUI, and FastAPI entrypoints using the same retrieval components

## Architecture

1. Put a public-domain Russian book as UTF-8 text into `data/raw/`.
2. Run `scripts/build_index.py` to:
   - load source text
   - normalize and chunk it
   - compute local embeddings
   - persist chunk metadata and vector index under `storage/`
3. Use `scripts/ask_cli.py`, `scripts/search_gui.py`, or the FastAPI `/ask` endpoint.
4. CLI and FastAPI call the same `rag_demo.pipeline.ask()` function; the GUI calls the shared retrieval components directly.

Core RAG logic is kept independent from FastAPI so it can be reused from tests, CLI, and other services.

The current demo corpus is `data/raw/warNpeace_v1.txt`, with a cleaned text file at
`data/processed/warNpeace_v1.cleaned.txt`.

## Project Layout

```text
rag-book-demo/
├── README.md
├── pyproject.toml
├── .env.example
├── data/
│   ├── raw/
│   │   └── warNpeace_v1.txt
│   └── processed/
│       └── warNpeace_v1.cleaned.txt
├── storage/
│   ├── chunks.jsonl
│   └── index.faiss
├── scripts/
│   ├── preprocess_book.py
│   ├── build_index.py
│   ├── ask_cli.py
│   └── search_gui.py
├── src/
│   └── rag_demo/
│       ├── __init__.py
│       ├── config.py
│       ├── schemas.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── retrieve.py
│       ├── generate.py
│       ├── pipeline.py
│       ├── search_gui.py
│       └── api.py
└── tests/
    ├── test_chunking.py
    ├── test_config.py
    ├── test_generate.py
    ├── test_preprocess_book.py
    ├── test_retrieval_smoke.py
    ├── test_search_gui.py
    └── test_vector_store.py
```

## Commands

```bash
poetry install --with dev
poetry run python scripts/preprocess_book.py
poetry run python scripts/build_index.py
poetry run python scripts/ask_cli.py "О чем эта книга?"
poetry run python scripts/search_gui.py
poetry run uvicorn rag_demo.api:app --reload
poetry run pytest
```

## Components

- `chunking.py`: paragraph-aware chunking helpers
- `embeddings.py`: local embedding model wrapper
- `vector_store.py`: local index persistence and search
- `retrieve.py`: top-k retrieval over stored chunks
- `generate.py`: answer synthesis from retrieved context, with retrieval-only fallback
- `pipeline.py`: shared ask flow used by CLI and API
- `search_gui.py`: Tkinter tool for manual inspection of vector search results
- `api.py`: thin FastAPI adapter around the pipeline

## LLM Generation

The project works without an LLM API key. If `GROQ_API_KEY` is not configured,
`generate.py` returns the most relevant retrieved chunk as a retrieval-only answer.

To enable Groq-backed generation, copy `.env.example` to `.env.local` and fill in
`GROQ_API_KEY`.

## Status

Working local RAG demo:

- ingestion and preprocessing scripts are present
- chunking, embeddings, FAISS storage, retrieval, generation, CLI, Tkinter GUI, and FastAPI are implemented
- a local index exists under `storage/`
- tests currently pass with `poetry run pytest`
