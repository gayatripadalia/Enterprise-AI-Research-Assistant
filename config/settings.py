
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Environment-backed application settings with safe local defaults."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Enterprise AI Research Assistant"
    environment: str = "development"
    api_prefix: str = "/api/v1"
    database_path: Path = PROJECT_ROOT / "data" / "app.db"
    upload_dir: Path = PROJECT_ROOT / "data" / "raw_documents"
    vector_db_dir: Path = PROJECT_ROOT / "data" / "vector_db"
    model_path: Path = PROJECT_ROOT / "models" / "tf_classifier.keras"
    labels_path: Path = PROJECT_ROOT / "models" / "labels.json"

    max_upload_mb: int = Field(default=25, ge=1, le=500)
    chunk_size: int = Field(default=1000, ge=300, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    default_top_k: int = Field(default=4, ge=1, le=20)
    max_top_k: int = Field(default=20, ge=1, le=100)
    min_answer_confidence: float = Field(default=0.08, ge=0, le=1)

    # LLM configuration
    llm_provider: str = "ollama"
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"

    # Ollama configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"

    log_level: str = "INFO"
    cors_origins: str = (
        "http://localhost,http://localhost:3000,http://localhost:5173,"
        "http://127.0.0.1:5173"
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return normalized, non-empty origins for CORS middleware."""
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @field_validator(
        "database_path",
        "upload_dir",
        "vector_db_dir",
        "model_path",
        "labels_path",
        mode="before",
    )
    @classmethod
    def resolve_relative_path(cls, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"local", "openai", "ollama"}:
            raise ValueError(
                "LLM_PROVIDER must be either 'local', 'openai', or 'ollama'"
            )
        return normalized

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if value >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return value

    def ensure_directories(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
