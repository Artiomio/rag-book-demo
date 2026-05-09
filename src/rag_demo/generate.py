"""Answer generation using retrieved context."""

from __future__ import annotations

from rag_demo.config import Settings, get_settings
from rag_demo.schemas import RetrievedChunk


SYSTEM_PROMPT = (
    "Ты отвечаешь только по предоставленным отрывкам книги. "
    "Если информации недостаточно, прямо скажи об этом. "
    "Отвечай кратко и по делу."
)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a compact prompt context."""

    lines: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        source = chunk.source or "unknown"
        lines.append(f"[{index}] source={source} score={chunk.score:.4f}")
        lines.append(chunk.text.strip())
        lines.append("")
    return "\n".join(lines).strip()


def _build_fallback_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    """Return a retrieval-only answer when LLM generation is unavailable."""

    if not chunks:
        return "Не удалось найти релевантные фрагменты для ответа."

    top_chunk = chunks[0]
    return (
        "LLM generation is disabled because no Groq API key is configured. "
        f"Most relevant chunk (score={top_chunk.score:.4f}): {top_chunk.text}"
    )


def _call_openai_compatible_llm(question: str, chunks: list[RetrievedChunk], settings: Settings) -> str:
    """Call an OpenAI-compatible chat completion endpoint."""

    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "The `openai` package is required for LLM generation."
        ) from exc

    client = OpenAI(
        api_key=settings.generation_api_key,
        base_url=settings.generation_base_url,
    )
    user_prompt = (
        f"Вопрос:\n{question}\n\n"
        f"Контекст:\n{_format_context(chunks)}\n\n"
        "Дай ответ только на основе контекста. Если контекста недостаточно, так и скажи."
    )
    response = client.chat.completions.create(
        model=settings.generation_model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The generation provider returned an empty answer.")
    return answer.strip()


def generate_answer(question: str, chunks: list[RetrievedChunk], settings: Settings | None = None) -> str:
    """Generate an answer from retrieved context.

    When no API key is configured, the function falls back to retrieval-only
    mode so the project remains usable without external LLM access.
    """

    if settings is None:
        settings = get_settings()

    if not settings.generation_enabled:
        return _build_fallback_answer(question, chunks)

    if settings.llm_provider != "groq":
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")

    return _call_openai_compatible_llm(question, chunks, settings)
