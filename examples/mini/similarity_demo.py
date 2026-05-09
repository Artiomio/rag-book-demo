"""Measure cosine similarity between hard-coded Russian sample sentences."""

from __future__ import annotations

import math


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SENTENCES = [
    "Анна читает книгу у окна.",
    "Девушка внимательно читает роман возле окна.",
    "На кухне закипает чайник.",
    "Сильный дождь стучит по крыше.",
]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot_product = sum(left_value * right_value for left_value, right_value in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot_product / (left_norm * right_norm)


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
    embeddings = model.encode(SENTENCES, convert_to_numpy=False, normalize_embeddings=True)

    print(f"Model: {MODEL_NAME}")
    print("Sentences:")
    for index, sentence in enumerate(SENTENCES, start=1):
        print(f"{index}. {sentence}")
    print()

    for anchor_index, anchor_sentence in enumerate(SENTENCES):
        scores: list[tuple[float, str]] = []
        for candidate_index, candidate_sentence in enumerate(SENTENCES):
            if anchor_index == candidate_index:
                continue
            score = cosine_similarity(embeddings[anchor_index], embeddings[candidate_index])
            scores.append((score, candidate_sentence))

        scores.sort(key=lambda item: item[0], reverse=True)
        print(f"Nearest neighbors for: {anchor_sentence}")
        for score, candidate_sentence in scores:
            print(f"  {score:.4f}  {candidate_sentence}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
