"""Compute embeddings for a few hard-coded Russian sample sentences."""

from __future__ import annotations

import sys


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SENTENCES = [
    "Анна читает книгу у окна.",
    "Вечером в городе начинается дождь.",
    "Мальчик ищет потерянное письмо.",
    "Книга лежит на старом деревянном столе.",
]


def main() -> int:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "Missing dependency: sentence-transformers. "
            "Install it with `pip install sentence-transformers`."
        )
        return 1

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(SENTENCES, convert_to_numpy=True, normalize_embeddings=False)

    print(f"Model: {MODEL_NAME}")
    print(f"Sentence count: {len(SENTENCES)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print()

    for index, (sentence, vector) in enumerate(zip(SENTENCES, embeddings, strict=True), start=1):
        preview = ", ".join(f"{value:.4f}" for value in vector[:8])
        print(f"{index}. {sentence}")
        print(f"   preview: [{preview}, ...]")
        print(f"   l2_norm: {(vector @ vector) ** 0.5:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
