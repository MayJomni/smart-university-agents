"""Nœuds de clarification, hors-périmètre et synthèse finale."""

from __future__ import annotations

from typing import Any

from src.agents.rag_agents import AGENT_ROLES
from src.config import get_logger, log_event
from src.state import AgentState

logger = get_logger(__name__)

DEFAULT_CLARIFICATION = (
    "Votre question est un peu ambiguë. Pourriez-vous préciser si elle concerne :\n"
    "1. Un **cours, TD ou examen** (Agent Pédagogique),\n"
    "2. Le **règlement, les inscriptions, le calendrier ou les stages/PFE** (Agent Administratif),\n"
    "3. Le **choix de filière, les parcours ou les débouchés** (Agent d'Orientation) ?"
)

OUT_OF_SCOPE_MESSAGE = (
    "Je suis désolé, cette question sort de mon périmètre d'assistant universitaire ENSTAB. "
    "Je peux uniquement vous aider sur trois domaines :\n"
    "- **Pédagogie** : supports de cours, TD, examens ;\n"
    "- **Administration** : règlement intérieur, inscriptions, calendrier académique, stages et PFE ;\n"
    "- **Orientation** : filières d'ingénieur (SETP, GIML, TIISE), parcours et débouchés."
)


def clarification_node(state: AgentState) -> dict[str, Any]:
    """Nœud gérant les questions ambiguës en demandant une précision ciblée."""
    custom_prompt = state.get("question_clarification", "").strip()
    message = custom_prompt if custom_prompt else DEFAULT_CLARIFICATION
    chemin = [*state.get("chemin_routage", []), "clarification"]
    log_event(logger, 20, "Demande de clarification émise")
    return {
        "agent_choisi": "clarification",
        "reponse": message,
        "sources": [],
        "documents_recuperes": [],
        "chemin_routage": chemin,
    }


def hors_perimetre_node(state: AgentState) -> dict[str, Any]:
    """Nœud refusant poliment les questions hors périmètre universitaire."""
    chemin = [*state.get("chemin_routage", []), "hors_perimetre"]
    log_event(logger, 20, "Question hors périmètre refusée poliment")
    return {
        "agent_choisi": "hors_perimetre",
        "reponse": OUT_OF_SCOPE_MESSAGE,
        "sources": [],
        "documents_recuperes": [],
        "chemin_routage": chemin,
    }


def _deduplicate_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Déduplique les sources sur (fichier, page, agent) en conservant le meilleur score."""
    seen: dict[tuple[str, int, str], dict[str, Any]] = {}
    for src in sources:
        key = (str(src.get("fichier")), int(src.get("page", 1)), str(src.get("agent")))
        if key not in seen or float(src.get("score", 0.0)) > float(seen[key].get("score", 0.0)):
            seen[key] = src
    return list(seen.values())


def synthese_node(state: AgentState) -> dict[str, Any]:
    """Nœud de synthèse finale : consolide les réponses (simples ou mixtes) et met à jour l'historique."""
    intention = state.get("intention", "ambigu")
    partielles = state.get("reponses_partielles", {})
    chemin = [*state.get("chemin_routage", []), "synthese"]
    sources = _deduplicate_sources(list(state.get("sources", [])))

    if intention in {"ambigu", "hors_perimetre"}:
        final_answer = state.get("reponse", "")
    elif len(partielles) == 1:
        final_answer = next(iter(partielles.values()))
    elif len(partielles) >= 2:
        sections: list[str] = []
        for agent_name, text in partielles.items():
            title = AGENT_ROLES.get(agent_name, {}).get("title", agent_name)
            sections.append(f"### {title}\n{text}")
        final_answer = "\n\n".join(sections)
    else:
        final_answer = state.get("reponse") or DEFAULT_CLARIFICATION

    # Mise à jour de l'historique de conversation de session
    historique = list(state.get("historique", []))
    historique.append(
        {
            "question": state["question"],
            "reponse": final_answer,
            "agent_choisi": state.get("agent_choisi", ""),
            "intention": intention,
        }
    )

    # Ajustement de la confiance globale avec le score moyen des documents si disponible
    route_conf = float(state.get("confiance", 0.8))
    if sources:
        avg_doc_score = sum(float(s.get("score", 0.0)) for s in sources) / len(sources)
        final_conf = round(0.6 * route_conf + 0.4 * avg_doc_score, 3)
    else:
        final_conf = round(route_conf, 3)

    log_event(
        logger,
        20,
        "Synthèse finale terminée",
        intention=intention,
        agent_choisi=state.get("agent_choisi"),
        sources=len(sources),
        confiance=final_conf,
    )

    return {
        "reponse": final_answer,
        "sources": sources,
        "confiance": final_conf,
        "historique": historique,
        "chemin_routage": chemin,
    }
