"""Retrieval orchestration over embedded questions and stored chunks."""

from rag_demo.embeddings import EmbeddingService
from rag_demo.schemas import RetrievedChunk
from rag_demo.vector_store import VectorStore


def retrieve(question: str, embedding_service: EmbeddingService, vector_store: VectorStore, top_k: int) -> list[RetrievedChunk]:
    """Retrieve top-k chunks relevant to the question."""

    query_embedding = embedding_service.embed_query(question)
    return vector_store.search(query_embedding, top_k=top_k)
