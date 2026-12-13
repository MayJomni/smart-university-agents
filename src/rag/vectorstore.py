"""Gestion des collections ChromaDB (une collection dédiée par agent)."""

from __future__ import annotations

import chromadb
from chromadb.api import ClientAPI
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from src.config import COLLECTIONS, Settings, get_logger, get_settings, log_event
from src.rag.embeddings import get_embeddings

logger = get_logger(__name__)


def get_chroma_client(settings: Settings | None = None) -> ClientAPI:
    """Crée un client ChromaDB persistant (local) ou HTTP (Docker)."""
    cfg = settings or get_settings()
    if cfg.chroma_mode == "http":
        log_event(
            logger,
            20,
            "Connexion au serveur ChromaDB HTTP",
            host=cfg.chroma_host,
            port=cfg.chroma_port,
        )
        return chromadb.HttpClient(host=cfg.chroma_host, port=cfg.chroma_port)

    persist_dir = cfg.chroma_persist_dir
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def get_collection_name(domain: str) -> str:
    """Retourne le nom exact de la collection ChromaDB associée à un domaine."""
    if domain not in COLLECTIONS:
        raise ValueError(
            f"Domaine inconnu : {domain!r}. Domaines valides : {list(COLLECTIONS.keys())}"
        )
    return COLLECTIONS[domain]


def get_vectorstore(
    domain: str,
    embeddings: Embeddings | None = None,
    settings: Settings | None = None,
    client: ClientAPI | None = None,
) -> Chroma:
    """Retourne le wrapper LangChain Chroma pour un agent spécialisé."""
    cfg = settings or get_settings()
    collection_name = get_collection_name(domain)
    resolved_client = client or get_chroma_client(cfg)
    resolved_embeddings = embeddings or get_embeddings()

    return Chroma(
        client=resolved_client,
        collection_name=collection_name,
        embedding_function=resolved_embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )


def reset_collection(domain: str, settings: Settings | None = None) -> None:
    """Supprime une collection existante si elle existe (pour ré-indexation propre)."""
    cfg = settings or get_settings()
    collection_name = get_collection_name(domain)
    client = get_chroma_client(cfg)
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)
        log_event(
            logger,
            20,
            "Collection ChromaDB supprimée pour ré-indexation",
            domain=domain,
            collection=collection_name,
        )
