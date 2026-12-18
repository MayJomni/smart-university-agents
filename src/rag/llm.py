"""Factory de modèles de langage (Ollama par défaut, Gemini en option) avec cache."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from src.config import Settings, get_logger, get_settings, log_event

logger = get_logger(__name__)


@lru_cache(maxsize=8)
def _cached_ollama(
    base_url: str,
    model: str,
    temperature: float,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
) -> ChatOllama:
    """Met en cache le client ChatOllama pour réutiliser la session HTTP et la mémoire modèle."""
    log_event(
        logger,
        20,
        "Initialisation LLM Ollama",
        provider="ollama",
        model=model,
        base_url=base_url,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )
    return ChatOllama(
        base_url=base_url,
        model=model,
        temperature=temperature,
        num_ctx=num_ctx,
        num_predict=num_predict,
        keep_alive=keep_alive,
    )


@lru_cache(maxsize=4)
def _cached_gemini(
    model: str,
    api_key: str,
    temperature: float,
    max_output_tokens: int | None,
) -> ChatGoogleGenerativeAI:
    """Met en cache le client Gemini."""
    log_event(
        logger,
        20,
        "Initialisation LLM Gemini",
        provider="gemini",
        model=model,
    )
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instancie ou récupère depuis le cache le LLM configuré.

    Args:
        provider: Fournisseur explicite (``ollama`` ou ``gemini``).
        model: Nom du modèle à surcharger si besoin.
        temperature: Température d'échantillonnage.
        max_tokens: Plafond de tokens générés (utile pour accélérer le coordinateur).
        settings: Instance ``Settings`` optionnelle (utile pour les tests).
    """
    cfg = settings or get_settings()
    resolved_provider = (provider or cfg.llm_provider).lower()
    resolved_temp = cfg.llm_temperature if temperature is None else temperature

    if resolved_provider == "ollama":
        resolved_model = model or cfg.ollama_model
        resolved_predict = max_tokens if max_tokens is not None else cfg.ollama_num_predict
        return _cached_ollama(
            base_url=cfg.ollama_base_url,
            model=resolved_model,
            temperature=resolved_temp,
            num_ctx=cfg.ollama_num_ctx,
            num_predict=resolved_predict,
            keep_alive=cfg.ollama_keep_alive,
        )

    if resolved_provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY est requis lorsque LLM_PROVIDER=gemini. "
                "Définissez-le dans votre fichier .env ou vos variables d'environnement."
            )
        resolved_model = model or cfg.gemini_model
        return _cached_gemini(
            model=resolved_model,
            api_key=cfg.gemini_api_key,
            temperature=resolved_temp,
            max_output_tokens=max_tokens,
        )

    raise ValueError(
        f"Fournisseur LLM non supporté : {resolved_provider!r}. "
        "Valeurs acceptées : 'ollama', 'gemini'."
    )
