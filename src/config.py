"""Configuration centralisée et logging structuré pour le système multi-agents."""

from __future__ import annotations

import json
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Noms des collections ChromaDB (une collection dédiée par agent spécialisé)
COLLECTIONS: dict[str, str] = {
    "pedagogique": "agent_pedagogique",
    "administratif": "agent_administratif",
    "orientation": "agent_orientation",
}

# Sous-dossiers de données associés à chaque domaine (où déposer les vrais documents)
DOMAIN_FOLDERS: dict[str, str] = {
    "pedagogique": "pedagogique",
    "administratif": "administratif",
    "orientation": "orientation",
}


class Settings(BaseSettings):
    """Paramètres applicatifs chargés depuis les variables d'environnement ou `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: Literal["ollama", "gemini"] = Field(default="ollama")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.1:8b")
    ollama_num_ctx: int = Field(default=2048, ge=512, le=32768)
    ollama_num_predict: int = Field(default=384, ge=64, le=4096)
    ollama_keep_alive: str = Field(default="15m")
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    # Embeddings
    embedding_provider: Literal["huggingface", "ollama"] = Field(default="huggingface")
    embedding_model: str = Field(default="intfloat/multilingual-e5-small")

    # ChromaDB
    chroma_mode: Literal["persistent", "http"] = Field(default="persistent")
    chroma_persist_dir: Path = Field(default=Path("chroma_db"))
    chroma_host: str = Field(default="localhost")
    chroma_port: int = Field(default=8000)

    # Données et RAG
    data_dir: Path = Field(default=Path("data"))
    chunk_size: int = Field(default=800, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    retrieval_top_k: int = Field(default=3, ge=1, le=20)
    retrieval_score_threshold: float = Field(default=0.30, ge=0.0, le=1.0)

    # Logging
    log_level: str = Field(default="INFO")


class StructuredFormatter(logging.Formatter):
    """Formateur de logs structurés au format JSON compact."""

    def format(self, record: logging.LogRecord) -> str:
        """Formate un enregistrement de log en JSON lisible."""
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str | None = None) -> None:
    """Configure le logger racine avec une sortie structurée sur stdout."""
    resolved_level = (level or get_settings().log_level).upper()
    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(StructuredFormatter())


def get_logger(name: str) -> logging.Logger:
    """Retourne un logger configuré pour un module donné."""
    configure_logging()
    return logging.getLogger(name)


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    **fields: Any,
) -> None:
    """Émet un log structuré enrichi de champs métier."""
    logger.log(level, message, extra={"extra_fields": fields})


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retourne l'instance singleton des paramètres applicatifs."""
    return Settings()
