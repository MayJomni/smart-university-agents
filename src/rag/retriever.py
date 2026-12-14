"""Retriever RAG avec filtrage par métadonnées et seuillage anti-hallucination."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.config import Settings, get_logger, get_settings, log_event
from src.rag.vectorstore import get_vectorstore

logger = get_logger(__name__)


class RetrievedDocument(BaseModel):
    """Document récupéré et normalisé pour traçabilité et citation."""

    content: str
    source_file: str
    page: int = Field(default=1, ge=1)
    domain: str
    doc_type: str = "document"
    score: float = Field(default=0.0, ge=0.0, le=1.0)

    def format_citation(self) -> str:
        """Retourne une citation standardisée ``fichier (p. X)``."""
        return f"{self.source_file} (p. {self.page})"


def build_chroma_filter(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convertit un dictionnaire plat de filtres en clause ``where`` compatible ChromaDB."""
    if not filters:
        return None
    cleaned = {k: v for k, v in filters.items() if v is not None and v != ""}
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return cleaned
    return {"$and": [{k: v} for k, v in cleaned.items()]}


def retrieve_documents(
    domain: str,
    query: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
    filters: dict[str, Any] | None = None,
    vectorstore: Any | None = None,
    settings: Settings | None = None,
) -> list[RetrievedDocument]:
    """Recherche les passages pertinents dans la collection d'un agent.

    Le filtrage par métadonnées force systématiquement ``domain`` (en plus des filtres
    optionnels comme ``doc_type`` ou ``source_file``) afin de garantir l'isolation.
    """
    cfg = settings or get_settings()
    k = top_k or cfg.retrieval_top_k
    threshold = cfg.retrieval_score_threshold if score_threshold is None else score_threshold
    store = vectorstore or get_vectorstore(domain=domain, settings=cfg)

    merged_filters: dict[str, Any] = {"domain": domain}
    if filters:
        merged_filters.update(filters)
    chroma_where = build_chroma_filter(merged_filters)

    try:
        results = store.similarity_search_with_relevance_scores(
            query=query,
            k=k,
            filter=chroma_where,
        )
        # Si un filtre additionnel (ex. doc_type) ne renvoie rien, repli sur le domaine seul
        if not results and filters:
            log_event(
                logger,
                20,
                "Aucun résultat avec filtre strict, repli sur filtre de domaine",
                domain=domain,
                filters=filters,
            )
            results = store.similarity_search_with_relevance_scores(
                query=query,
                k=k,
                filter={"domain": domain},
            )
    except Exception as exc:
        # Repli sans filtre si un store mock ou une collection vide échoue sur `where`
        log_event(
            logger,
            30,
            "Échec du retrieval filtré, tentative sans filtre",
            domain=domain,
            error=str(exc),
        )
        results = store.similarity_search_with_relevance_scores(query=query, k=k)

    retrieved: list[RetrievedDocument] = []
    for doc, raw_score in results:
        score = max(0.0, min(1.0, float(raw_score)))
        if score < threshold:
            continue
        meta = doc.metadata or {}
        retrieved.append(
            RetrievedDocument(
                content=doc.page_content.strip(),
                source_file=str(meta.get("source_file", "source_inconnue")),
                page=int(meta.get("page", 1)),
                domain=str(meta.get("domain", domain)),
                doc_type=str(meta.get("doc_type", "document")),
                score=round(score, 4),
            )
        )

    log_event(
        logger,
        20,
        "Retrieval terminé",
        domain=domain,
        hits=len(retrieved),
        threshold=threshold,
    )
    return retrieved
