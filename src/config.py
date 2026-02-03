"""AegisRAG configuration via pydantic-settings (environment / .env)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    AEGIS_PORT: int = Field(8000, ge=1, le=65535)

    # Retrieval
    CHUNK_SIZE: int = Field(500, ge=50, le=5000)
    TOP_K: int = Field(3, ge=1, le=20)
    MIN_RETRIEVAL_SCORE: float = Field(0.10, ge=-1.0, le=1.0)  # cosine similarity floor for a chunk to count
    MIN_ANSWER_SCORE: float = Field(0.05, ge=0.0, le=1.0)  # extractive-QA confidence floor

    # Models
    EMBED_MODEL: str = "all-MiniLM-L6-v2"
    QA_MODEL: str = "deepset/roberta-base-squad2"
    WHISPER_MODEL: str = "base"

    # Paths / tools
    TESSERACT_CMD: str = ""  # empty = auto-detect (PATH, then the Windows default)
    DATA_DIR: str = ""  # empty = <project>/data
    AUDIT_LOG: str = ""  # empty = <project>/.aegis_audit.log

    # Security
    AEGIS_AUDIT_KEY: str = ""  # HMAC key for the audit ledger; empty = key file next to the log
    ALLOWED_HOSTS: str = "127.0.0.1,localhost,::1"  # accepted Host / Origin hostnames

    @property
    def data_dir(self) -> Path:
        return Path(self.DATA_DIR) if self.DATA_DIR else ROOT / "data"

    @property
    def allowed_hosts(self) -> set[str]:
        return {h.strip().lower() for h in self.ALLOWED_HOSTS.split(",") if h.strip()}


settings = Settings()
