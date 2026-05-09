"""Local vector index persistence and search interfaces."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag_demo.config import get_settings
from rag_demo.schemas import ChunkRecord, RetrievedChunk


INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "chunks.jsonl"


class VectorStore:
    """Minimal FAISS-backed local vector store."""

    def __init__(self, storage_dir: Path | None = None) -> None:
        self.storage_dir = storage_dir or get_settings().storage_dir
        self.records: list[ChunkRecord] = []
        self._index = None

    @property
    def index_path(self) -> Path:
        return self.storage_dir / INDEX_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.storage_dir / METADATA_FILENAME

    @property
    def index(self):
        if self._index is None:
            raise RuntimeError("Vector index is not initialized.")
        return self._index

    def add(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        """Add chunk vectors to the index."""

        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return

        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - depends on local environment
            raise RuntimeError("The `faiss-cpu` package is required for vector search.") from exc

        vectors = np.asarray(embeddings, dtype="float32")
        if vectors.ndim != 2:
            raise ValueError("embeddings must be a 2D array.")

        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        elif self.index.d != vectors.shape[1]:
            raise ValueError("embedding dimensions do not match the existing index.")

        self.index.add(vectors)
        self.records.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Search the index and return top-k chunks."""

        if top_k <= 0:
            return []
        if not self.records:
            return []

        query = np.asarray([query_embedding], dtype="float32")
        scores, indices = self.index.search(query, min(top_k, len(self.records)))

        results: list[RetrievedChunk] = []
        for score, index in zip(scores[0], indices[0], strict=True):
            if index < 0:
                continue
            record = self.records[int(index)]
            results.append(
                RetrievedChunk(
                    chunk_id=record.chunk_id,
                    text=record.text,
                    score=float(score),
                    source=record.source,
                    char_start=record.char_start,
                    char_end=record.char_end,
                )
            )
        return results

    def save(self) -> None:
        """Persist index and metadata to local storage."""

        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - depends on local environment
            raise RuntimeError("The `faiss-cpu` package is required for vector search.") from exc

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with self.metadata_path.open("w", encoding="utf-8") as file:
            for record in self.records:
                file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, storage_dir: Path | None = None) -> "VectorStore":
        """Load an existing local vector store."""

        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - depends on local environment
            raise RuntimeError("The `faiss-cpu` package is required for vector search.") from exc

        store = cls(storage_dir=storage_dir)
        if not store.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {store.index_path}")
        if not store.metadata_path.exists():
            raise FileNotFoundError(f"Missing chunk metadata: {store.metadata_path}")

        store._index = faiss.read_index(str(store.index_path))
        with store.metadata_path.open("r", encoding="utf-8") as file:
            store.records = [ChunkRecord(**json.loads(line)) for line in file if line.strip()]

        if store.index.ntotal != len(store.records):
            raise ValueError(
                f"FAISS index has {store.index.ntotal} vectors but metadata has "
                f"{len(store.records)} records."
            )
        return store
