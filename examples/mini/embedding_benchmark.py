"""Estimate local embedding time for a larger Russian corpus.

The benchmark embeds a small synthetic Russian sample and extrapolates the
measured throughput to larger corpus sizes. It is intentionally independent
from src/rag_demo while chunking and ingestion are still being designed.
"""

from __future__ import annotations

import argparse
import math
import time


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CORPUS_SIZES = [2_000_000, 4_000_000]
SAMPLE_PARAGRAPH = (
    "Князь Андрей вошел в комнату и остановился у окна. "
    "В гостиной говорили о войне, дороге, письмах и странной перемене в доме. "
    "Он слушал рассеянно, но каждое слово казалось ему важным и тяжелым. "
)


def estimate_chunk_count(corpus_chars: int, chunk_size: int, chunk_overlap: int) -> int:
    """Estimate sliding-window chunk count for a corpus size in characters."""

    if corpus_chars <= 0:
        return 0
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    if corpus_chars <= chunk_size:
        return 1

    step = chunk_size - chunk_overlap
    return math.ceil((corpus_chars - chunk_size) / step) + 1


def build_sample_chunks(count: int, chunk_size: int) -> list[str]:
    """Create synthetic Russian chunks with stable approximate length."""

    repeats = math.ceil(chunk_size / len(SAMPLE_PARAGRAPH)) + 1
    base_text = (SAMPLE_PARAGRAPH * repeats)[:chunk_size]
    return [f"{base_text} [{index}]" for index in range(count)]


def format_duration(seconds: float) -> str:
    """Format duration for command-line output."""

    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m {rest:.0f}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark local embedding throughput.")
    parser.add_argument("--model", default=MODEL_NAME, help="Sentence-transformers model name.")
    parser.add_argument("--sample-chunks", type=int, default=128, help="Chunks to embed for the timing sample.")
    parser.add_argument("--chunk-size", type=int, default=800, help="Approximate chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=120, help="Chunk overlap in characters.")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size.")
    parser.add_argument(
        "--corpus-sizes",
        type=int,
        nargs="+",
        default=DEFAULT_CORPUS_SIZES,
        help="Corpus sizes in characters to extrapolate to.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the model if it is not already in the local cache.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Missing dependency: sentence-transformers.")
        return 1

    print(f"Model: {args.model}")
    print(f"Chunk size: {args.chunk_size}")
    print(f"Chunk overlap: {args.chunk_overlap}")
    print(f"Batch size: {args.batch_size}")
    print(f"Sample chunks: {args.sample_chunks}")
    print(f"Download allowed: {args.allow_download}")
    print()

    load_started = time.perf_counter()
    model = SentenceTransformer(args.model, local_files_only=not args.allow_download)
    load_seconds = time.perf_counter() - load_started

    chunks = build_sample_chunks(args.sample_chunks, args.chunk_size)

    warmup_count = min(8, len(chunks))
    if warmup_count:
        model.encode(
            chunks[:warmup_count],
            batch_size=args.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    measure_started = time.perf_counter()
    embeddings = model.encode(
        chunks,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embed_seconds = time.perf_counter() - measure_started

    chunks_per_second = len(chunks) / embed_seconds

    print(f"Model load time: {format_duration(load_seconds)}")
    print(f"Measured embedding time: {format_duration(embed_seconds)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Throughput: {chunks_per_second:.2f} chunks/s")
    print()
    print("Estimated corpus embedding time:")

    for corpus_chars in args.corpus_sizes:
        chunk_count = estimate_chunk_count(corpus_chars, args.chunk_size, args.chunk_overlap)
        estimated_seconds = chunk_count / chunks_per_second
        print(
            f"- {corpus_chars:,} chars -> {chunk_count:,} chunks -> "
            f"{format_duration(estimated_seconds)}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
