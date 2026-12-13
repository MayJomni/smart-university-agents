"""Factory d'embeddings multilingues (FR / EN / AR) via HuggingFace ou Ollama."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings

from src.config import Settings, get_logger, get_settings, log_event

logger = get_logger(__name__)


class E5PrefixedEmbeddings(Embeddings):
    """Ajoute les préfixes recommandés ``query:`` / ``passage:`` pour les modèles E5."""

    def __init__(self, base_embeddings: Embeddings) -> None:
        self._base = base_embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [text if text.startswith("passage: ") else f"passage: {text}" for text in texts]
        return self._base.embed_documents(prefixed)

    def embed_query(self, text: str) -> list[float]:
        prefixed = text if text.startswith("query: ") else f"query: {text}"
        return self._base.embed_query(prefixed)


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    """Construit le modèle d'embeddings multilingue configuré."""
    cfg = settings or get_settings()
    provider = cfg.embedding_provider.lower()
    model_name = cfg.embedding_model

    if provider == "huggingface":
        log_event(
            logger,
            20,
            "Initialisation embeddings HuggingFace",
            provider="huggingface",
            model=model_name,
        )
        try:
            # Utilise d'abord le cache local pour éviter les appels réseau inutiles
            base: Embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu", "local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception:
            base = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
    elif provider == "ollama":
        log_event(
            logger,
            20,
            "Initialisation embeddings Ollama",
            provider="ollama",
            model=model_name,
            base_url=cfg.ollama_base_url,
        )
        base = OllamaEmbeddings(
            model=model_name,
            base_url=cfg.ollama_base_url,
        )
    else:
        raise ValueError(
            f"Fournisseur d'embeddings non supporté : {provider!r}. "
            "Valeurs acceptées : 'huggingface', 'ollama'."
        )

    if "e5" in model_name.lower():
        return E5PrefixedEmbeddings(base)
    return base


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Retourne un singleton d'embeddings pour éviter de recharger le modèle en RAM."""
    return build_embeddings()
