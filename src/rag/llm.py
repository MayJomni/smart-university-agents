"""Factory de modèles de langage (Ollama par défaut, Gemini en option)."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from src.config import Settings, get_logger, get_settings, log_event

logger = get_logger(__name__)


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instancie le LLM configuré via variables d'environnement.

    Args:
        provider: Fournisseur explicite (``ollama`` ou ``gemini``).
        model: Nom du modèle à surcharger si besoin.
        temperature: Température d'échantillonnage.
        settings: Instance ``Settings`` optionnelle (utile pour les tests).

    Returns:
        Modèle de chat compatible LangChain.
    """
    cfg = settings or get_settings()
    resolved_provider = (provider or cfg.llm_provider).lower()
    resolved_temp = cfg.llm_temperature if temperature is None else temperature

    if resolved_provider == "ollama":
        resolved_model = model or cfg.ollama_model
        log_event(
            logger,
            20,
            "Initialisation LLM Ollama",
            provider="ollama",
            model=resolved_model,
            base_url=cfg.ollama_base_url,
        )
        return ChatOllama(
            base_url=cfg.ollama_base_url,
            model=resolved_model,
            temperature=resolved_temp,
        )

    if resolved_provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY est requis lorsque LLM_PROVIDER=gemini. "
                "Définissez-le dans votre fichier .env ou vos variables d'environnement."
            )
        resolved_model = model or cfg.gemini_model
        log_event(
            logger,
            20,
            "Initialisation LLM Gemini",
            provider="gemini",
            model=resolved_model,
        )
        return ChatGoogleGenerativeAI(
            model=resolved_model,
            google_api_key=cfg.gemini_api_key,
            temperature=resolved_temp,
        )

    raise ValueError(
        f"Fournisseur LLM non supporté : {resolved_provider!r}. "
        "Valeurs acceptées : 'ollama', 'gemini'."
    )
