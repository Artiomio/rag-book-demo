"""Chunking helpers for Russian long-form text."""

from __future__ import annotations

import re

from rag_demo.schemas import ChunkRecord


_LINE_SPACES_RE = re.compile(r"[ \t]+")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize technical whitespace while preserving the author's text."""

    normalized = text.replace("\ufeff", "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\xa0", " ")

    lines = [_LINE_SPACES_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    normalized = "\n".join(lines)
    normalized = _EXCESS_BLANK_LINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def _validate_chunk_args(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def _split_paragraphs(text: str) -> list[str]:
    return [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]


def _split_long_paragraph(paragraph: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split one oversized paragraph with a simple overlapping window."""

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    start = 0

    while start < len(paragraph):
        chunk = paragraph[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(paragraph):
            break
        start += step

    return chunks


def _overlap_prefix(previous_chunk: str, chunk_overlap: int) -> str:
    if chunk_overlap == 0:
        return ""
    return previous_chunk[-chunk_overlap:].strip()


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split source text into paragraph-aware overlapping chunks."""

    _validate_chunk_args(chunk_size, chunk_overlap)

    normalized = normalize_text(text)
    if not normalized:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []

    def current_text() -> str:
        return "\n\n".join(current_parts).strip()

    def flush_current() -> None:
        chunk = current_text()
        if chunk:
            chunks.append(chunk)
        current_parts.clear()

    for paragraph in _split_paragraphs(normalized):
        if len(paragraph) > chunk_size:
            flush_current()
            for chunk in _split_long_paragraph(paragraph, chunk_size, chunk_overlap):
                chunks.append(chunk)
            continue

        candidate_parts = [*current_parts, paragraph]
        candidate = "\n\n".join(candidate_parts).strip()
        if len(candidate) <= chunk_size:
            current_parts.append(paragraph)
            continue

        flush_current()
        if chunks:
            prefix = _overlap_prefix(chunks[-1], chunk_overlap)
            if prefix:
                current_parts.append(prefix)
        current_parts.append(paragraph)

    flush_current()
    return chunks


def build_chunk_records(
    text: str,
    source: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkRecord]:
    """Build chunk metadata records with offsets into the normalized text."""

    normalized = normalize_text(text)
    chunks = chunk_text(normalized, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    records: list[ChunkRecord] = []
    search_start = 0

    for index, chunk in enumerate(chunks):
        match_start = normalized.find(chunk, search_start)
        if match_start == -1:
            retry_start = max(0, search_start - chunk_overlap - chunk_size)
            match_start = normalized.find(chunk, retry_start)
        if match_start == -1:
            raise ValueError(f"Could not locate chunk {index} in normalized text.")

        match_end = match_start + len(chunk)
        records.append(
            ChunkRecord(
                chunk_id=f"{source}:{index:06d}",
                text=chunk,
                source=source,
                char_start=match_start,
                char_end=match_end,
            )
        )
        search_start = max(match_start + 1, match_end - chunk_overlap)

    return records
