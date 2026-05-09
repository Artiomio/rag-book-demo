"""Tests for answer generation behavior."""

from rag_demo.config import Settings
from rag_demo.generate import generate_answer
from rag_demo.schemas import RetrievedChunk


def test_generate_answer_falls_back_without_api_key() -> None:
    """Retrieval-only mode should remain usable without LLM credentials."""

    settings = Settings(generation_api_key=None)
    chunks = [
        RetrievedChunk(
            chunk_id="1",
            text="Книга лежит на столе у окна.",
            score=0.91,
            source="sample.txt",
        )
    ]

    answer = generate_answer("Где находится книга?", chunks, settings=settings)

    assert "LLM generation is disabled" in answer
    assert "Книга лежит на столе у окна." in answer


def test_generate_answer_handles_empty_retrieval_result() -> None:
    """Fallback mode should be explicit when nothing was retrieved."""

    settings = Settings(generation_api_key=None)

    answer = generate_answer("Где находится книга?", [], settings=settings)

    assert answer == "Не удалось найти релевантные фрагменты для ответа."
