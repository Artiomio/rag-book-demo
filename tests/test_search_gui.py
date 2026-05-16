"""Tests for search GUI formatting helpers."""

from rag_demo.schemas import RetrievedChunk
from rag_demo.search_gui import format_chunk_details, format_chunk_title


def test_format_chunk_title_includes_score_source_and_location() -> None:
    chunk = RetrievedChunk(
        chunk_id="warNpeace_v1.cleaned.txt:000001",
        text="Князь Андрей вошел в комнату.",
        score=0.81234,
        source="warNpeace_v1.cleaned.txt",
        char_start=10,
        char_end=42,
    )

    title = format_chunk_title(chunk, 2)

    assert title == (
        "2. warNpeace_v1.cleaned.txt:000001 | score=0.8123 | "
        "warNpeace_v1.cleaned.txt chars 10-42"
    )


def test_format_chunk_details_strips_chunk_text() -> None:
    chunk = RetrievedChunk(
        chunk_id="sample:000001",
        text="  Текст фрагмента.\n",
        score=0.5,
        source=None,
    )

    details = format_chunk_details(chunk, 1)

    assert "unknown" in details
    assert details.endswith("Текст фрагмента.")
