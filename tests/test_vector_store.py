"""Tests for local FAISS vector store persistence and search."""

from __future__ import annotations

from pathlib import Path

from rag_demo.schemas import ChunkRecord
from rag_demo.vector_store import VectorStore


def test_vector_store_saves_loads_and_searches(tmp_path: Path) -> None:
    records = [
        ChunkRecord(
            chunk_id="sample:000000",
            text="Книга лежит на столе.",
            source="sample.txt",
            char_start=0,
            char_end=22,
        ),
        ChunkRecord(
            chunk_id="sample:000001",
            text="В саду цветут яблони.",
            source="sample.txt",
            char_start=24,
            char_end=45,
        ),
    ]
    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    store = VectorStore(storage_dir=tmp_path)
    store.add(records, embeddings)
    store.save()

    loaded = VectorStore.load(storage_dir=tmp_path)
    results = loaded.search([0.9, 0.1], top_k=1)

    assert results[0].chunk_id == "sample:000000"
    assert results[0].text == "Книга лежит на столе."
    assert results[0].source == "sample.txt"
    assert results[0].char_start == 0
    assert results[0].char_end == 22


def test_vector_store_validates_chunk_embedding_count(tmp_path: Path) -> None:
    store = VectorStore(storage_dir=tmp_path)

    try:
        store.add([], [[1.0, 0.0]])
    except ValueError as exc:
        assert "same length" in str(exc)
    else:
        raise AssertionError("Expected ValueError.")
