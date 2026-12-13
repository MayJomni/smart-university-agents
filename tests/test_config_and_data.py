"""Tests de configuration, génération de PDF et pipeline d'ingestion."""

from __future__ import annotations

from pathlib import Path

from src.config import COLLECTIONS, Settings
from src.ingest import infer_doc_type, load_file_documents, split_documents
from src.utils.generate_demo_pdfs import generate_all_demo_pdfs


def test_collections_are_distinct_per_agent() -> None:
    """Vérifie que chaque agent spécialisé possède sa propre collection ChromaDB."""
    assert len(COLLECTIONS) == 3
    assert len(set(COLLECTIONS.values())) == 3
    assert set(COLLECTIONS.keys()) == {"pedagogique", "administratif", "orientation"}


def test_settings_defaults_without_secrets() -> None:
    """Vérifie les valeurs par défaut sécurisées sans secret codé en dur."""
    cfg = Settings(_env_file=None)
    assert cfg.llm_provider == "ollama"
    assert cfg.gemini_api_key is None
    assert cfg.chroma_mode == "persistent"


def test_infer_doc_type() -> None:
    """Vérifie la déduction de catégorie documentaire."""
    assert infer_doc_type(Path("cours_intro_ia_ml.pdf")) == "cours"
    assert infer_doc_type(Path("td_bases_de_donnees_sql.md")) == "td"
    assert infer_doc_type(Path("reglement_interieur_etudes.pdf")) == "reglement"
    assert infer_doc_type(Path("calendrier_academique_2025_2026.md")) == "calendrier"
    assert infer_doc_type(Path("guide_stage_pfe.pdf")) == "stage_pfe"
    assert infer_doc_type(Path("catalogue_filieres_enstab.pdf")) == "catalogue_filieres"


def test_generate_demo_pdfs_and_load(tmp_path: Path) -> None:
    """Vérifie la création des PDF multi-pages et leur chargement avec numéros de page."""
    created = generate_all_demo_pdfs(data_dir=tmp_path)
    assert len(created) == 4
    for pdf_path in created:
        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 1000

    docs = load_file_documents(created[0], domain="pedagogique")
    assert len(docs) == 5
    assert [d.metadata["page"] for d in docs] == [1, 2, 3, 4, 5]
    assert all(d.metadata["domain"] == "pedagogique" for d in docs)

    chunks = split_documents(docs, chunk_size=400, chunk_overlap=50)
    assert len(chunks) >= 5
    assert all("chunk_index" in c.metadata for c in chunks)
