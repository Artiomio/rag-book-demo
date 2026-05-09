"""Preprocess a raw public-domain book text into a cleaner UTF-8 corpus file."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_demo.chunking import normalize_text
from rag_demo.config import get_settings


DEFAULT_INPUT_NAME = "warNpeace_v1.txt"
DEFAULT_OUTPUT_NAME = "warNpeace_v1.cleaned.txt"
START_MARKER = "ВОЙНА И МИР"
END_MARKER = "\nКомментарии:"


def clean_libru_text(text: str) -> str:
    """Remove obvious Lib.ru wrapper text while preserving the book body."""

    normalized = normalize_text(text)

    start_index = normalized.find(START_MARKER)
    if start_index != -1:
        normalized = normalized[start_index:]

    end_index = normalized.rfind(END_MARKER)
    if end_index != -1:
        normalized = normalized[:end_index]

    return normalize_text(normalized)


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Clean a raw book text file for indexing.")
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.raw_data_dir / DEFAULT_INPUT_NAME,
        help="Raw UTF-8 text file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.processed_data_dir / DEFAULT_OUTPUT_NAME,
        help="Cleaned UTF-8 text file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    raw_text = args.input.read_text(encoding="utf-8")
    cleaned_text = clean_libru_text(raw_text)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(cleaned_text + "\n", encoding="utf-8")

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Input chars: {len(raw_text):,}")
    print(f"Output chars: {len(cleaned_text):,}")
    print(f"Removed chars: {len(raw_text) - len(cleaned_text):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
