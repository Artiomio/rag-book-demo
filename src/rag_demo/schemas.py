"""Shared schemas for the RAG pipeline and API layer."""

from dataclasses import dataclass, field


@dataclass(slots=True)
class ChunkRecord:
    """A chunk ready for embedding and metadata persistence."""

    chunk_id: str
    text: str
    source: str
    char_start: int
    char_end: int


@dataclass(slots=True)
class RetrievedChunk:
    """A single retrieved chunk returned by vector search."""

    chunk_id: str
    text: str
    score: float
    source: str | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass(slots=True)
class AskResponse:
    """Pipeline response returned to both CLI and API callers."""

    answer: str
    chunks: list[RetrievedChunk] = field(default_factory=list)


@dataclass(slots=True)
class AskRequest:
    """Simple request model for asking the system a question."""

    question: str
