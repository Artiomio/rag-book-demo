"""Tests for Russian long-form text chunking."""

import pytest

from rag_demo.chunking import build_chunk_records, chunk_text, normalize_text


def test_normalize_text_keeps_content_but_cleans_technical_whitespace() -> None:
    raw_text = "\ufeffПервая\xa0строка.  \r\n\r\n\r\n  Вторая\t\tстрока.  "

    normalized = normalize_text(raw_text)

    assert normalized == "Первая строка.\n\nВторая строка."


def test_chunk_text_returns_empty_list_for_blank_input() -> None:
    assert chunk_text(" \n\n\t ", chunk_size=100, chunk_overlap=20) == []


def test_chunk_text_groups_paragraphs_without_exceeding_target_when_possible() -> None:
    text = "\n\n".join(
        [
            "Первый короткий абзац.",
            "Второй короткий абзац.",
            "Третий короткий абзац.",
        ]
    )

    chunks = chunk_text(text, chunk_size=60, chunk_overlap=10)

    assert len(chunks) == 2
    assert chunks[0] == "Первый короткий абзац.\n\nВторой короткий абзац."
    assert "Третий короткий абзац." in chunks[1]


def test_chunk_text_adds_overlap_between_paragraph_chunks() -> None:
    text = "\n\n".join(
        [
            "Анна Павловна встречала гостей в гостиной.",
            "Пьер вошел позднее и сразу привлек внимание.",
        ]
    )

    chunks = chunk_text(text, chunk_size=52, chunk_overlap=16)

    assert len(chunks) == 2
    assert chunks[1].startswith(chunks[0][-16:].strip())
    assert "Пьер вошел" in chunks[1]


def test_chunk_text_splits_oversized_paragraph_with_overlap() -> None:
    text = "0123456789" * 12

    chunks = chunk_text(text, chunk_size=50, chunk_overlap=10)

    assert [len(chunk) for chunk in chunks] == [50, 50, 40]
    assert chunks[1].startswith(chunks[0][-10:])
    assert chunks[2].startswith(chunks[1][-10:])


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (100, -1),
        (100, 100),
        (100, 120),
    ],
)
def test_chunk_text_validates_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("текст", chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_build_chunk_records_adds_ids_source_and_offsets() -> None:
    text = "\n\n".join(
        [
            "Анна Павловна встречала гостей в гостиной.",
            "Пьер вошел позднее и сразу привлек внимание.",
        ]
    )

    records = build_chunk_records(
        text,
        source="sample.txt",
        chunk_size=52,
        chunk_overlap=16,
    )

    assert [record.chunk_id for record in records] == [
        "sample.txt:000000",
        "sample.txt:000001",
    ]
    assert all(record.source == "sample.txt" for record in records)
    for record in records:
        assert normalize_text(text)[record.char_start : record.char_end] == record.text
