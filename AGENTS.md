# AGENTS.md

## Project Goal

Build a small portfolio-grade Python RAG demo over a public-domain Russian book for AI Engineer / LLM-RAG job applications.

## Engineering Rules

- Keep the implementation simple, explicit, and inspectable.
- Prefer local-first components where practical.
- Avoid premature abstractions and unnecessary framework complexity.
- Add tests for core behavior as implementation is introduced.
- Keep modules narrowly scoped and easy to review.

## Preferred Stack

- Python 3.11+
- `sentence-transformers` for local embeddings
- FAISS for the local vector index
- JSONL for chunk metadata persistence
- FastAPI for the API layer
- Simple scripts for ingestion and CLI workflows

## Architectural Rules

- Core RAG logic must remain independent from FastAPI.
- CLI and API must call the same shared pipeline function.
- Retrieval, generation, chunking, embeddings, and vector storage should remain separate modules.
- The project should support a retrieval-only mode that works without an LLM API key.

## Safety Rules

- Do not install packages without explicit user approval.
- Do not run network commands without explicit user approval.
- Do not use `sudo`.
- Do not create commits without explicit user approval.
