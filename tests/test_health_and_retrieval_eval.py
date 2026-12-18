"""Tests pour le healthcheck, le fallback de filtres, le benchmark retrieval et les helpers UI."""

from __future__ import annotations

from pathlib import Path

from app.streamlit_app import format_conversation_markdown, run_rag_preview
from langchain_core.documents import Document
from src.config import Settings
from src.evaluate import evaluate_retrieval_only, generate_retrieval_markdown_report
from src.rag.health import check_chroma_health, check_llm_health, check_system_health
from src.rag.llm import get_llm
from src.rag.retriever import retrieve_documents


def test_check_llm_health_gemini_missing_key() -> None:
    """Vérifie le statut Gemini lorsque la clé API est absente."""
    cfg = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=None)
    status = check_llm_health(cfg)
    assert status["provider"] == "gemini"
    assert status["ready"] is False


def test_check_llm_health_gemini_present_key() -> None:
    """Vérifie le statut Gemini lorsque la clé API est fournie."""
    cfg = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="test-key")
    status = check_llm_health(cfg)
    assert status["ready"] is True


def test_check_llm_health_ollama_unreachable() -> None:
    """Vérifie que l'absence d'Ollama retourne ready=False proprement sans exception."""
    cfg = Settings(_env_file=None, llm_provider="ollama", ollama_base_url="http://127.0.0.1:59999")
    status = check_llm_health(cfg, timeout=0.2)
    assert status["provider"] == "ollama"
    assert status["ready"] is False


def test_check_chroma_and_system_health(tmp_path: Path) -> None:
    """Vérifie le diagnostic ChromaDB et le diagnostic global."""
    cfg = Settings(
        _env_file=None,
        chroma_persist_dir=tmp_path / "chroma",
        llm_provider="gemini",
        gemini_api_key=None,
    )
    chroma_status = check_chroma_health(cfg)
    assert chroma_status["ready"] is True
    assert chroma_status["total_chunks"] == 0

    full = check_system_health(cfg)
    assert "llm" in full and "chroma" in full


def test_retriever_metadata_filter_fallback() -> None:
    """Vérifie le repli sur le filtre domaine seul si un filtre doc_type ne renvoie aucun hit."""

    class FilterAwareStore:
        def similarity_search_with_relevance_scores(self, query, k=4, filter=None):
            if filter and "$and" in filter:
                return []
            return [
                (
                    Document(
                        page_content="Contenu calendrier",
                        metadata={
                            "source_file": "calendrier_academique_2025_2026.md",
                            "page": 1,
                            "domain": "administratif",
                            "doc_type": "calendrier",
                        },
                    ),
                    0.82,
                )
            ]

    cfg = Settings(_env_file=None, retrieval_score_threshold=0.5)
    hits = retrieve_documents(
        domain="administratif",
        query="examens",
        filters={"doc_type": "inexistant"},
        vectorstore=FilterAwareStore(),
        settings=cfg,
    )
    assert len(hits) == 1
    assert hits[0].source_file == "calendrier_academique_2025_2026.md"


def test_evaluate_retrieval_only_and_report(tmp_path: Path, monkeypatch) -> None:
    """Vérifie le calcul Recall@k / MRR et le rapport Markdown en mode retrieval-only."""

    def fake_retrieve(domain: str, query: str, score_threshold: float = 0.0, top_k: int = 4):
        from src.rag.retriever import RetrievedDocument

        if "couscous" in query.lower() or "météo" in query.lower():
            return [
                RetrievedDocument(
                    content="Hors sujet",
                    source_file="autre.md",
                    page=1,
                    domain=domain,
                    score=0.45,
                )
            ]
        return [
            RetrievedDocument(
                content="Passage pertinent",
                source_file="cours_intro_ia_ml.pdf",
                page=1,
                domain=domain,
                score=0.89,
            )
        ]

    monkeypatch.setattr("src.evaluate.retrieve_documents", fake_retrieve)
    questions = [
        {
            "id": "Q01",
            "question": "Note module IA ?",
            "expected_intent": "pedagogique",
            "expected_agents": ["agent_pedagogique"],
            "expected_sources": ["cours_intro_ia_ml.pdf"],
        },
        {
            "id": "Q28",
            "question": "Recette couscous ?",
            "expected_intent": "hors_perimetre",
            "expected_agents": [],
            "expected_sources": [],
        },
    ]
    metrics = evaluate_retrieval_only(questions)
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["oos_max_score"] == 0.45

    out = tmp_path / "retrieval_report.md"
    md = generate_retrieval_markdown_report(metrics, out)
    assert out.exists()
    assert "Recall@4" in md


def test_streamlit_helpers(monkeypatch) -> None:
    """Vérifie le formatage d'export Markdown et le mode Aperçu RAG."""
    md = format_conversation_markdown(
        [
            {"role": "user", "content": "Bonjour"},
            {
                "role": "assistant",
                "content": "Réponse [cours.pdf, p. 1]",
                "sources": [{"fichier": "cours.pdf", "page": 1, "score": 0.9}],
            },
        ],
        thread_id="abc123",
    )
    assert "Session `abc123`" in md
    assert "cours.pdf" in md

    from src.rag.retriever import RetrievedDocument

    monkeypatch.setattr(
        "app.streamlit_app.retrieve_documents",
        lambda domain, query, filters=None: (
            [
                RetrievedDocument(
                    content="Extrait SQL",
                    source_file="td_bases_de_donnees_sql.md",
                    page=1,
                    domain=domain,
                    score=0.88,
                )
            ]
            if domain == "pedagogique"
            else []
        ),
    )
    preview = run_rag_preview("Différence WHERE HAVING ?", domain_choice="Auto")
    assert preview["intention"] == "pedagogique"
    assert len(preview["sources"]) == 1


def test_get_llm_caches_ollama_and_supports_max_tokens() -> None:
    """Vérifie la mise en cache du client Ollama et la surcharge max_tokens."""
    cfg = Settings(_env_file=None, llm_provider="ollama", ollama_model="llama3.1:8b")
    llm_default = get_llm(settings=cfg)
    llm_cached = get_llm(settings=cfg)
    llm_short = get_llm(max_tokens=160, settings=cfg)

    assert llm_default is llm_cached
    assert llm_default is not llm_short
    assert llm_short.num_predict == 160
    assert llm_default.num_ctx == 2048


def test_enstab_dataset_covers_clubs_campus_and_iot() -> None:
    """Vérifie la présence des ressources ENSTAB enrichies dans les 3 domaines."""
    assert Path("data/orientation/presentation_enstab_borj_cedria.md").exists()
    assert Path("data/pedagogique/programme_tronc_commun_ta_enstab.md").exists()
    assert Path("data/pedagogique/cours_systemes_embarques_iot_enstab.md").exists()
    assert Path("data/administratif/vie_etudiante_services_campus_enstab.md").exists()
