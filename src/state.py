"""Définition de l'état partagé typé et des schémas structurés du graphe LangGraph."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

IntentionType = Literal[
    "pedagogique",
    "administratif",
    "orientation",
    "mixte",
    "ambigu",
    "hors_perimetre",
]

SpecializedAgentName = Literal[
    "agent_pedagogique",
    "agent_administratif",
    "agent_orientation",
]


class SourceCitation(BaseModel):
    """Source documentaire citée dans la réponse finale."""

    fichier: str
    page: int = Field(default=1, ge=1)
    agent: str
    extrait: str
    score: float = Field(default=0.0, ge=0.0, le=1.0)


class IntentClassification(BaseModel):
    """Sortie structurée du nœud coordinateur."""

    intention: IntentionType = Field(
        description="Catégorie d'intention détectée pour la question de l'étudiant."
    )
    agents_cibles: list[SpecializedAgentName] = Field(
        default_factory=list,
        description=(
            "Liste ordonnée d'agents spécialisés à solliciter "
            "(1 agent pour intention simple, 2 agents pour intention mixte, vide sinon)."
        ),
    )
    sous_questions: dict[str, str] = Field(
        default_factory=dict,
        description="Sous-question ciblée par agent (utile notamment pour les questions mixtes).",
    )
    confiance: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Score de confiance du routage entre 0.0 et 1.0.",
    )
    raison: str = Field(
        default="",
        description="Justification brève du choix de routage.",
    )
    question_clarification: str = Field(
        default="",
        description="Question de précision à poser à l'étudiant si intention == 'ambigu'.",
    )


class AgentState(TypedDict, total=False):
    """État partagé circulant entre les nœuds du graphe LangGraph."""

    # Champs principaux exigés par l'architecture
    question: str
    historique: list[dict[str, str]]
    intention: IntentionType
    agent_choisi: str
    documents_recuperes: list[dict[str, Any]]
    reponse: str
    sources: list[dict[str, Any]]
    confiance: float

    # Champs internes d'orchestration et de traçabilité
    agents_cibles: list[str]
    agents_executes: list[str]
    sous_questions: dict[str, str]
    reponses_partielles: dict[str, str]
    chemin_routage: list[str]
    question_clarification: str
    raison_routage: str
    filtres_metadata: dict[str, str]
