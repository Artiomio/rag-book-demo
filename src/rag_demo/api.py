"""FastAPI adapter for the shared RAG pipeline."""

from rag_demo.pipeline import ask
from rag_demo.schemas import AskRequest, AskResponse

try:
    from fastapi import FastAPI
except ImportError:  # pragma: no cover - optional dependency guard
    FastAPI = None


if FastAPI is not None:
    app = FastAPI(title="rag-book-demo")

    @app.get("/health")
    def health() -> dict[str, str]:
        """Simple health endpoint for local development."""
        return {"status": "ok"}

    @app.post("/ask", response_model=None)
    def ask_endpoint(request: AskRequest) -> AskResponse:
        """Thin API wrapper around the shared pipeline function."""
        return ask(request.question)
else:
    app = None
