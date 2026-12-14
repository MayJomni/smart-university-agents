"""Tests du graphe multi-agents LangGraph (routage, mixte, ambigu, hors-périmètre, mémoire)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from src.agents.rag_agents import INSUFFICIENT_CONTEXT_MESSAGE
from src.graph import build_graph, export_mermaid_diagram


class ScriptedUniversityLLM(BaseChatModel):
    """LLM factice déterministe qui inspecte le prompt pour simuler coordinateur + agents RAG."""

    @property
    def _llm_type(self) -> str:
        return "scripted-university-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        system_text = str(messages[0].content)
        user_text = str(messages[-1].content)

        if "agent coordinateur" in system_text.lower():
            q_lower = user_text.split("Nouvelle question de l'étudiant :")[-1].lower()
            if "météo" in q_lower or "couscous" in q_lower:
                payload = {
                    "intention": "hors_perimetre",
                    "agents_cibles": [],
                    "sous_questions": {},
                    "confiance": 0.98,
                    "raison": "Sujet non universitaire.",
                    "question_clarification": "",
                }
            elif "date limite" in q_lower and "pour le pfe" not in user_text.lower():
                payload = {
                    "intention": "ambigu",
                    "agents_cibles": [],
                    "sous_questions": {},
                    "confiance": 0.88,
                    "raison": "Date limite non précisée.",
                    "question_clarification": "Précisez s'il s'agit de l'inscription ou du PFE.",
                }
            elif "pour le pfe" in q_lower:
                payload = {
                    "intention": "administratif",
                    "agents_cibles": ["agent_administratif"],
                    "sous_questions": {"agent_administratif": "Date limite convention PFE"},
                    "confiance": 0.94,
                    "raison": "Suite d'une clarification sur le PFE.",
                    "question_clarification": "",
                }
            elif "tiise" in q_lower and "soutenances" in q_lower:
                payload = {
                    "intention": "mixte",
                    "agents_cibles": ["agent_orientation", "agent_administratif"],
                    "sous_questions": {
                        "agent_orientation": "Débouchés TIISE",
                        "agent_administratif": "Dates soutenances PFE",
                    },
                    "confiance": 0.93,
                    "raison": "Combine orientation TIISE et calendrier PFE.",
                    "question_clarification": "",
                }
            elif "lasso" in q_lower or "sql" in q_lower:
                payload = {
                    "intention": "pedagogique",
                    "agents_cibles": ["agent_pedagogique"],
                    "sous_questions": {},
                    "confiance": 0.96,
                    "raison": "Question de cours.",
                    "question_clarification": "",
                }
            elif "absence" in q_lower or "pfe" in q_lower:
                payload = {
                    "intention": "administratif",
                    "agents_cibles": ["agent_administratif"],
                    "sous_questions": {},
                    "confiance": 0.95,
                    "raison": "Question administrative.",
                    "question_clarification": "",
                }
            else:
                payload = {
                    "intention": "orientation",
                    "agents_cibles": ["agent_orientation"],
                    "sous_questions": {},
                    "confiance": 0.91,
                    "raison": "Question d'orientation.",
                    "question_clarification": "",
                }
            msg = AIMessage(content=json.dumps(payload, ensure_ascii=False))
        else:
            # Réponse ancrée dans la première source présente dans le prompt
            if "cours_intro_ia_ml.pdf" in user_text:
                msg = AIMessage(
                    content="L1 (Lasso) annule des poids, L2 (Ridge) les réduit [cours_intro_ia_ml.pdf, p. 3]."
                )
            elif "reglement_interieur_etudes.pdf" in user_text:
                msg = AIMessage(
                    content="Le seuil est de 3 absences non justifiées [reglement_interieur_etudes.pdf, p. 1]."
                )
            elif "calendrier_academique_2025_2026.md" in user_text:
                msg = AIMessage(
                    content="Les soutenances de PFE ont lieu du 22 au 30 juin 2026 [calendrier_academique_2025_2026.md, p. 1]."
                )
            elif "guide_parcours_debouches.md" in user_text:
                msg = AIMessage(
                    content="La filière TIISE mène aux métiers d'Ingénieur IA et Data Scientist [guide_parcours_debouches.md, p. 1]."
                )
            else:
                msg = AIMessage(content="Je ne sais pas.")

        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeVectorStore:
    """Faux vectorstore en mémoire pour tester les agents RAG sans chargement de modèle."""

    def __init__(self, docs: list[tuple[Document, float]]) -> None:
        self._docs = docs

    def similarity_search_with_relevance_scores(
        self, query: str, k: int = 4, filter: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        return self._docs[:k]


def _make_fake_stores() -> dict[str, Any]:
    return {
        "pedagogique": FakeVectorStore(
            [
                (
                    Document(
                        page_content="L1 (Lasso) vs L2 (Ridge) : parcimonie vs réduction des poids.",
                        metadata={
                            "source_file": "cours_intro_ia_ml.pdf",
                            "page": 3,
                            "domain": "pedagogique",
                            "doc_type": "cours",
                        },
                    ),
                    0.88,
                )
            ]
        ),
        "administratif": FakeVectorStore(
            [
                (
                    Document(
                        page_content="Seuil de 3 absences non justifiées ; soutenances PFE 22-30 juin 2026.",
                        metadata={
                            "source_file": "calendrier_academique_2025_2026.md",
                            "page": 1,
                            "domain": "administratif",
                            "doc_type": "calendrier",
                        },
                    ),
                    0.85,
                )
            ]
        ),
        "orientation": FakeVectorStore(
            [
                (
                    Document(
                        page_content="TIISE mène aux métiers d'Ingénieur IA et Data Scientist.",
                        metadata={
                            "source_file": "guide_parcours_debouches.md",
                            "page": 1,
                            "domain": "orientation",
                            "doc_type": "debouches",
                        },
                    ),
                    0.90,
                )
            ]
        ),
    }


def test_single_agent_routing_and_sources() -> None:
    """Vérifie le routage pédagogique et l'affichage des sources."""
    graph = build_graph(
        llm=ScriptedUniversityLLM(),
        vectorstores=_make_fake_stores(),
    )
    out = graph.invoke(
        {"question": "Différence entre Lasso L1 et Ridge L2 ?", "historique": []},
        config={"configurable": {"thread_id": "sess-1"}},
    )
    assert out["intention"] == "pedagogique"
    assert out["agent_choisi"] == "agent_pedagogique"
    assert out["chemin_routage"] == ["coordinateur", "agent_pedagogique", "synthese"]
    assert len(out["sources"]) == 1
    assert out["sources"][0]["fichier"] == "cours_intro_ia_ml.pdf"
    assert "cours_intro_ia_ml.pdf" in out["reponse"]


def test_mixed_query_combines_two_agents() -> None:
    """Vérifie qu'une question mixte sollicite 2 agents et consolide les deux sources."""
    graph = build_graph(
        llm=ScriptedUniversityLLM(),
        vectorstores=_make_fake_stores(),
    )
    out = graph.invoke(
        {
            "question": "Quels sont les débouchés de TIISE et les dates des soutenances de PFE ?",
            "historique": [],
        },
        config={"configurable": {"thread_id": "sess-mix"}},
    )
    assert out["intention"] == "mixte"
    assert out["chemin_routage"] == [
        "coordinateur",
        "agent_orientation",
        "agent_administratif",
        "synthese",
    ]
    assert len(out["sources"]) == 2
    assert "Agent d'Orientation" in out["reponse"]
    assert "Agent Administratif" in out["reponse"]


def test_ambiguous_then_clarified_with_session_memory() -> None:
    """Vérifie la clarification puis la résolution au tour suivant dans la même session."""
    graph = build_graph(
        llm=ScriptedUniversityLLM(),
        vectorstores=_make_fake_stores(),
    )
    cfg = {"configurable": {"thread_id": "sess-mem"}}

    turn1 = graph.invoke({"question": "C'est quand la date limite ?", "historique": []}, config=cfg)
    assert turn1["intention"] == "ambigu"
    assert turn1["chemin_routage"] == ["coordinateur", "clarification", "synthese"]
    assert len(turn1["historique"]) == 1

    turn2 = graph.invoke(
        {"question": "Pour le PFE", "historique": turn1["historique"]},
        config=cfg,
    )
    assert turn2["intention"] == "administratif"
    assert len(turn2["historique"]) == 2


def test_out_of_scope_refusal() -> None:
    """Vérifie le refus poli sans source pour une question hors périmètre."""
    graph = build_graph(
        llm=ScriptedUniversityLLM(),
        vectorstores=_make_fake_stores(),
    )
    out = graph.invoke(
        {"question": "Quelle est la météo demain ?", "historique": []},
        config={"configurable": {"thread_id": "sess-oos"}},
    )
    assert out["intention"] == "hors_perimetre"
    assert out["sources"] == []
    assert out["chemin_routage"] == ["coordinateur", "hors_perimetre", "synthese"]
    assert "hors" in out["reponse"].lower() or "périmètre" in out["reponse"].lower()


def test_zero_hallucination_when_no_relevant_docs() -> None:
    """Vérifie la réponse 'Je ne sais pas' si aucun document ne dépasse le seuil."""
    stores = _make_fake_stores()
    stores["pedagogique"] = FakeVectorStore([])
    graph = build_graph(
        llm=ScriptedUniversityLLM(),
        vectorstores=stores,
    )
    out = graph.invoke(
        {"question": "Explique la régularisation Lasso", "historique": []},
        config={"configurable": {"thread_id": "sess-empty"}},
    )
    assert out["reponse"] == INSUFFICIENT_CONTEXT_MESSAGE
    assert out["sources"] == []


def test_rag_appends_verified_citation_if_llm_omits_it() -> None:
    """Vérifie que l'agent RAG garantit l'affichage de la source même si le LLM l'omet."""
    from src.agents.rag_agents import agent_pedagogique_node

    class SilentCitationLLM(ScriptedUniversityLLM):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="L1 annule des poids et L2 les réduit.")
                    )
                ]
            )

    res = agent_pedagogique_node(
        state={"question": "Différence L1 L2 ?", "historique": []},
        llm=SilentCitationLLM(),
        vectorstore=_make_fake_stores()["pedagogique"],
    )
    assert "cours_intro_ia_ml.pdf" in res["reponses_partielles"]["agent_pedagogique"]


def test_mermaid_export(tmp_path: Path) -> None:
    """Vérifie la génération du diagramme Mermaid du graphe LangGraph."""
    out_file = tmp_path / "graph.mmd"
    mermaid = export_mermaid_diagram(out_file)
    assert "coordinateur" in mermaid
    assert "agent_pedagogique" in mermaid
    assert "synthese" in mermaid
    assert out_file.exists()
