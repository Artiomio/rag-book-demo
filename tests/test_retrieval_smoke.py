"""Smoke tests for retrieval orchestration."""

from rag_demo.retrieve import retrieve
from rag_demo.schemas import RetrievedChunk


class FakeEmbeddingService:
    def embed_query(self, query: str) -> list[float]:
        assert query == "Где находится книга?"
        return [1.0, 0.0]


class FakeVectorStore:
    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        assert query_embedding == [1.0, 0.0]
        assert top_k == 2
        return [
            RetrievedChunk(
                chunk_id="sample:000001",
                text="Книга лежит на столе.",
                score=0.9,
                source="sample.txt",
            )
        ]


def test_retrieve_embeds_query_and_searches_vector_store() -> None:
    chunks = retrieve(
        "Где находится книга?",
        embedding_service=FakeEmbeddingService(),  # type: ignore[arg-type]
        vector_store=FakeVectorStore(),  # type: ignore[arg-type]
        top_k=2,
    )

    assert chunks[0].chunk_id == "sample:000001"
    assert chunks[0].text == "Книга лежит на столе."
