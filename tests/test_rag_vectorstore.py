"""Tests de la couche RAG ChromaDB (isolation par collection, filtres, seuils)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.embeddings import Embeddings
from src.config import Settings
from src.ingest import ingest_all
from src.rag.retriever import build_chroma_filter, retrieve_documents
from src.rag.vectorstore import get_vectorstore
from src.utils.generate_demo_pdfs import generate_all_demo_pdfs


class DeterministicHashEmbeddings(Embeddings):
    """Embeddings déterministes légers basés sur n-grammes pour tests sans modèle lourd."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = text.lower().split()
        for tok in tokens:
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_build_chroma_filter() -> None:
    """Vérifie le formatage des filtres simples et composés ($and) pour ChromaDB."""
    assert build_chroma_filter(None) is None
    assert build_chroma_filter({}) is None
    assert build_chroma_filter({"domain": "pedagogique"}) == {"domain": "pedagogique"}
    assert build_chroma_filter({"domain": "pedagogique", "doc_type": "cours"}) == {
        "$and": [{"domain": "pedagogique"}, {"doc_type": "cours"}]
    }


def test_ingestion_and_collection_isolation(tmp_path: Path, monkeypatch) -> None:
    """Vérifie l'ingestion dans 3 collections isolées et le retrieval filtré."""
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma"
    generate_all_demo_pdfs(data_dir=data_dir)
    (data_dir / "pedagogique" / "note_sql.md").write_text(
        "# SQL\nWHERE filtre les lignes avant GROUP BY, HAVING filtre après.",
        encoding="utf-8",
    )

    cfg = Settings(
        _env_file=None,
        data_dir=data_dir,
        chroma_persist_dir=chroma_dir,
        retrieval_score_threshold=0.05,
    )
    fake_emb = DeterministicHashEmbeddings()
    monkeypatch.setattr("src.rag.vectorstore.get_embeddings", lambda: fake_emb)

    summary = ingest_all(data_dir=data_dir, reset=True, settings=cfg)
    assert summary["pedagogique"]["chunks"] > 0
    assert summary["administratif"]["chunks"] > 0
    assert summary["orientation"]["chunks"] > 0

    ped_store = get_vectorstore("pedagogique", embeddings=fake_emb, settings=cfg)
    admin_store = get_vectorstore("administratif", embeddings=fake_emb, settings=cfg)

    ped_hits = retrieve_documents(
        domain="pedagogique",
        query="WHERE HAVING GROUP BY SQL",
        vectorstore=ped_store,
        settings=cfg,
    )
    assert len(ped_hits) > 0
    assert all(h.domain == "pedagogique" for h in ped_hits)

    # Le filtrage sur un doc_type inexistant dans administratif doit renvoyer 0 résultat
    empty_hits = retrieve_documents(
        domain="administratif",
        query="WHERE HAVING SQL",
        filters={"doc_type": "td"},
        score_threshold=0.95,
        vectorstore=admin_store,
        settings=cfg,
    )
    assert empty_hits == []
