"""Embedding model wrapper for local sentence-transformers inference."""

from __future__ import annotations

from typing import Any


class EmbeddingService:
    """Thin lazy-loading interface around a local embedding model."""

    def __init__(self, model_name: str, batch_size: int = 32, show_progress_bar: bool = False) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.show_progress_bar = show_progress_bar
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        """Load the sentence-transformers model on first use."""

        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on local environment
                raise RuntimeError(
                    "The `sentence-transformers` package is required for embeddings."
                ) from exc

            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts for ingestion."""

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=self.show_progress_bar,
        )
        return embeddings.astype("float32").tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed one query for retrieval."""

        return self.embed_texts([query])[0]
