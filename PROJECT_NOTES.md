# PROJECT_NOTES.md

## Decision Log

- We are building a portfolio-grade RAG demo.
- The corpus will be a public-domain Russian book.
- Embeddings should be computed locally with `sentence-transformers`.
- The vector index should use FAISS.
- Chunk metadata should be stored in JSONL.
- The primary interface should be CLI-first.
- FastAPI should be a thin service layer over the shared pipeline.
- Retrieval-only mode should work without an LLM API key.

## Current Status

- Project structure and implementation are present.
- The demo corpus is Tolstoy's `warNpeace_v1.txt`.
- A cleaned text file exists under `data/processed/`.
- The local FAISS index and chunk metadata exist under `storage/`.
- CLI and FastAPI both call the shared `rag_demo.pipeline.ask()` function.
- A Tkinter GUI is available for manual inspection of vector search results.
- Retrieval-only mode works without an LLM API key.
- Groq-backed generation is supported through `GROQ_API_KEY`.
- Tests currently pass.

## Next Steps

- Keep README and notes synchronized as behavior changes.
- Run a CLI smoke test after rebuilding the index.
- Use `poetry run python scripts/search_gui.py` for manual search inspection.
- Start the FastAPI app locally when validating the API surface.
- Commit follow-up changes after review.
