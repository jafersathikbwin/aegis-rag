"""AegisRAG configuration via pydantic-settings (environment / .env)."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Retrieval
    CHUNK_SIZE: int = 500
    TOP_K: int = 3
    MIN_RETRIEVAL_SCORE: float = 0.10  # cosine similarity floor for a chunk to count
    MIN_ANSWER_SCORE: float = 0.05  # extractive-QA confidence floor

    # Models
    EMBED_MODEL: str = "all-MiniLM-L6-v2"
    QA_MODEL: str = "deepset/roberta-base-squad2"
    WHISPER_MODEL: str = "base"


settings = Settings()
