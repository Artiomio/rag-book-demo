"""Tests for local environment-driven settings."""

from __future__ import annotations

from pathlib import Path

from rag_demo.config import _load_config_env, _parse_env_file


def test_parse_env_file_ignores_comments_and_blank_lines(tmp_path: Path) -> None:
    """Simple env parsing should keep only valid KEY=VALUE lines."""

    env_file = tmp_path / ".env.local"
    env_file.write_text(
        "\n".join(
            [
                "# comment",
                "",
                "GROQ_API_KEY=test-key",
                "RAG_DEMO_GENERATION_MODEL=llama-test",
            ]
        ),
        encoding="utf-8",
    )

    parsed = _parse_env_file(env_file)

    assert parsed == {
        "GROQ_API_KEY": "test-key",
        "RAG_DEMO_GENERATION_MODEL": "llama-test",
    }


def test_load_config_env_prefers_env_local_over_env(tmp_path: Path) -> None:
    """Local secret overrides should beat the shared `.env` file."""

    (tmp_path / ".env").write_text("GROQ_API_KEY=shared-key\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("GROQ_API_KEY=local-key\n", encoding="utf-8")

    values = _load_config_env(tmp_path)

    assert values["GROQ_API_KEY"] == "local-key"
