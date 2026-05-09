"""Demonstrate a tiny in-memory FAISS search over hard-coded sentences."""

from __future__ import annotations


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DOCUMENTS = [
    "Анна читает книгу у окна.",
    "Старый почтальон принес письмо ранним утром.",
    "В саду цветут яблони после теплой весны.",
    "На столе лежит раскрытая книга с заметками на полях.",
]
QUERY = "Где находится книга?"
TOP_K = 3


def main() -> int:
    try:
        import faiss
    except ImportError:
        print("Missing dependency: faiss-cpu. Install it with `pip install faiss-cpu`.")
        return 1

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "Missing dependency: sentence-transformers. "
            "Install it with `pip install sentence-transformers`."
        )
        return 1

    model = SentenceTransformer(MODEL_NAME)
    document_embeddings = model.encode(DOCUMENTS, convert_to_numpy=True, normalize_embeddings=True)
    query_embedding = model.encode([QUERY], convert_to_numpy=True, normalize_embeddings=True)

    index = faiss.IndexFlatIP(document_embeddings.shape[1])
    index.add(document_embeddings)

    scores, indices = index.search(query_embedding, TOP_K)

    print(f"Model: {MODEL_NAME}")
    print(f"Query: {QUERY}")
    print(f"Index size: {index.ntotal}")
    print()
    print("Top matches:")

    for rank, (match_index, score) in enumerate(zip(indices[0], scores[0], strict=True), start=1):
        print(f"{rank}. score={score:.4f}  text={DOCUMENTS[match_index]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
