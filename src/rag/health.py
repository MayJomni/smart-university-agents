"""Vérification de santé (healthcheck) des services LLM et ChromaDB."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from src.config import COLLECTIONS, Settings, get_settings
from src.rag.vectorstore import get_chroma_client


def check_llm_health(settings: Settings | None = None, timeout: float = 1.5) -> dict[str, Any]:
    """Vérifie la disponibilité du fournisseur LLM configuré sans lever d'exception."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "gemini":
        has_key = bool(cfg.gemini_api_key and cfg.gemini_api_key.strip())
        return {
            "provider": "gemini",
            "model": cfg.gemini_model,
            "ready": has_key,
            "detail": "Clé API Gemini configurée"
            if has_key
            else "GEMINI_API_KEY manquante dans .env",
        }

    # Ollama local ou Docker
    url = f"{cfg.ollama_base_url.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", [])]
        model_ready = any(
            m == cfg.ollama_model or m.startswith(f"{cfg.ollama_model}:") for m in models
        )
        detail = (
            f"Ollama actif ({cfg.ollama_model} disponible)"
            if model_ready
            else f"Ollama actif, modèle '{cfg.ollama_model}' à télécharger (`ollama pull {cfg.ollama_model}`)"
        )
        return {
            "provider": "ollama",
            "model": cfg.ollama_model,
            "ready": model_ready,
            "detail": detail,
            "available_models": models,
        }
    except Exception:
        return {
            "provider": "ollama",
            "model": cfg.ollama_model,
            "ready": False,
            "detail": f"Serveur Ollama injoignable sur {cfg.ollama_base_url}",
            "available_models": [],
        }


def check_chroma_health(settings: Settings | None = None) -> dict[str, Any]:
    """Vérifie l'accès à ChromaDB et compte les chunks par collection."""
    cfg = settings or get_settings()
    counts: dict[str, int] = {}
    try:
        client = get_chroma_client(cfg)
        existing = {c.name for c in client.list_collections()}
        for domain, col_name in COLLECTIONS.items():
            counts[domain] = client.get_collection(col_name).count() if col_name in existing else 0
        return {
            "ready": True,
            "mode": cfg.chroma_mode,
            "collections": counts,
            "total_chunks": sum(counts.values()),
        }
    except Exception as exc:
        return {
            "ready": False,
            "mode": cfg.chroma_mode,
            "collections": {d: -1 for d in COLLECTIONS},
            "total_chunks": 0,
            "error": str(exc),
        }


def check_system_health(settings: Settings | None = None) -> dict[str, Any]:
    """Retourne un diagnostic complet du système (LLM + ChromaDB + Embeddings)."""
    cfg = settings or get_settings()
    return {
        "llm": check_llm_health(cfg),
        "chroma": check_chroma_health(cfg),
        "embedding_provider": cfg.embedding_provider,
        "embedding_model": cfg.embedding_model,
    }


if __name__ == "__main__":
    print(json.dumps(check_system_health(), indent=2, ensure_ascii=False))
