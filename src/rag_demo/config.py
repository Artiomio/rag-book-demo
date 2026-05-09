"""Application configuration objects and path helpers."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    """Static project settings for the RAG demo.

    TODO:
    - Add runtime validation for required settings.
    """

    project_root: Path = Path(__file__).resolve().parents[2]
    raw_data_dir: Path = project_root / "data" / "raw"
    processed_data_dir: Path = project_root / "data" / "processed"
    storage_dir: Path = project_root / "storage"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    llm_provider: str = "groq"
    generation_api_key: str | None = None
    generation_base_url: str = "https://api.groq.com/openai/v1"
    generation_model_name: str = "llama-3.3-70b-versatile"

    @property
    def generation_enabled(self) -> bool:
        """Return whether LLM-backed generation is configured."""

        return bool(self.generation_api_key)


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE env file.

    The parser is intentionally minimal and supports the format used by the
    local project config files.
    """

    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")

    return values


def _load_config_env(project_root: Path) -> dict[str, str]:
    """Load config values from local env files and process env.

    Precedence:
    1. `.env`
    2. `.env.local`
    3. process environment
    """

    env_values: dict[str, str] = {}
    for filename in (".env", ".env.local"):
        env_values.update(_parse_env_file(project_root / filename))
    env_values.update(os.environ)
    return env_values


def get_settings() -> Settings:
    """Return application settings.

    Load project settings from local env files and process environment.
    """

    project_root = Path(__file__).resolve().parents[2]
    env = _load_config_env(project_root)

    return Settings(
        project_root=project_root,
        raw_data_dir=project_root / "data" / "raw",
        processed_data_dir=project_root / "data" / "processed",
        storage_dir=project_root / "storage",
        chunk_size=int(env.get("RAG_DEMO_CHUNK_SIZE", 800)),
        chunk_overlap=int(env.get("RAG_DEMO_CHUNK_OVERLAP", 120)),
        top_k=int(env.get("RAG_DEMO_TOP_K", 4)),
        embedding_model_name=env.get(
            "RAG_DEMO_EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        llm_provider=env.get("RAG_DEMO_LLM_PROVIDER", "groq"),
        generation_api_key=env.get("GROQ_API_KEY") or None,
        generation_base_url=env.get(
            "RAG_DEMO_GENERATION_BASE_URL",
            "https://api.groq.com/openai/v1",
        ),
        generation_model_name=env.get(
            "RAG_DEMO_GENERATION_MODEL",
            "llama-3.3-70b-versatile",
        ),
    )
