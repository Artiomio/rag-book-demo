"""Shared RAG pipeline used by both CLI and FastAPI."""

from pathlib import Path

from rag_demo.chunking import build_chunk_records
from rag_demo.config import Settings, get_settings
from rag_demo.embeddings import EmbeddingService
from rag_demo.generate import generate_answer
from rag_demo.retrieve import retrieve
from rag_demo.schemas import AskResponse
from rag_demo.vector_store import VectorStore


DEFAULT_PROCESSED_BOOK = "warNpeace_v1.cleaned.txt"


def _default_processed_book_path(settings: Settings) -> Path:
    return settings.processed_data_dir / DEFAULT_PROCESSED_BOOK


def build_index(settings: Settings | None = None, input_path: Path | None = None) -> None:
    """Build and persist the local retrieval index."""

    if settings is None:
        settings = get_settings()

    book_path = input_path or _default_processed_book_path(settings)
    text = book_path.read_text(encoding="utf-8")
    records = build_chunk_records(
        text,
        source=book_path.name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    embedding_service = EmbeddingService(settings.embedding_model_name, show_progress_bar=True)
    embeddings = embedding_service.embed_texts([record.text for record in records])

    vector_store = VectorStore(storage_dir=settings.storage_dir)
    vector_store.add(records, embeddings)
    vector_store.save()


def ask(question: str, settings: Settings | None = None) -> AskResponse:
    """Answer a question using the shared retrieval pipeline."""

    if settings is None:
        settings = get_settings()

    embedding_service = EmbeddingService(settings.embedding_model_name)
    vector_store = VectorStore.load(storage_dir=settings.storage_dir)
    chunks = retrieve(
        question=question,
        embedding_service=embedding_service,
        vector_store=vector_store,
        top_k=settings.top_k,
    )
    answer = generate_answer(question, chunks, settings=settings)
    return AskResponse(answer=answer, chunks=chunks)
