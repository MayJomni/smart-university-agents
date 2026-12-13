"""Construction et compilation du graphe multi-agents LangGraph."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.coordinator import coordinator_node
from src.agents.rag_agents import (
    agent_administratif_node,
    agent_orientation_node,
    agent_pedagogique_node,
)
from src.agents.special_nodes import (
    clarification_node,
    hors_perimetre_node,
    synthese_node,
)
from src.state import AgentState


def route_from_coordinator(state: AgentState) -> str:
    """Arête conditionnelle après le coordinateur."""
    intention = state.get("intention", "ambigu")
    targets = state.get("agents_cibles", [])

    if intention == "ambigu":
        return "clarification"
    if intention == "hors_perimetre":
        return "hors_perimetre"
    if targets:
        return targets[0]
    return "clarification"


def route_after_specialized_agent(state: AgentState) -> str:
    """Enchaîne sur un 2e agent spécialisé si la question est mixte, sinon passe à la synthèse."""
    targets = state.get("agents_cibles", [])
    executed = set(state.get("agents_executes", []))
    for agent_name in targets:
        if agent_name not in executed:
            return agent_name
    return "synthese"


def build_graph(
    llm: BaseChatModel | None = None,
    vectorstores: dict[str, Any] | None = None,
    use_checkpointer: bool = True,
) -> Any:
    """Construit et compile le StateGraph multi-agents.

    Args:
        llm: LLM optionnel injecté (utile pour les tests unitaires avec mock).
        vectorstores: Dictionnaire optionnel ``{domain: vectorstore}`` pour les tests.
        use_checkpointer: Active ``MemorySaver`` pour la mémoire conversationnelle par session.
    """
    stores = vectorstores or {}
    builder = StateGraph(AgentState)

    builder.add_node("coordinateur", partial(coordinator_node, llm=llm))
    builder.add_node(
        "agent_pedagogique",
        partial(
            agent_pedagogique_node,
            llm=llm,
            vectorstore=stores.get("pedagogique"),
        ),
    )
    builder.add_node(
        "agent_administratif",
        partial(
            agent_administratif_node,
            llm=llm,
            vectorstore=stores.get("administratif"),
        ),
    )
    builder.add_node(
        "agent_orientation",
        partial(
            agent_orientation_node,
            llm=llm,
            vectorstore=stores.get("orientation"),
        ),
    )
    builder.add_node("clarification", clarification_node)
    builder.add_node("hors_perimetre", hors_perimetre_node)
    builder.add_node("synthese", synthese_node)

    builder.add_edge(START, "coordinateur")

    builder.add_conditional_edges(
        "coordinateur",
        route_from_coordinator,
        {
            "agent_pedagogique": "agent_pedagogique",
            "agent_administratif": "agent_administratif",
            "agent_orientation": "agent_orientation",
            "clarification": "clarification",
            "hors_perimetre": "hors_perimetre",
        },
    )

    specialized = ("agent_pedagogique", "agent_administratif", "agent_orientation")
    for agent_node in specialized:
        edge_map = {other: other for other in specialized if other != agent_node}
        edge_map["synthese"] = "synthese"
        builder.add_conditional_edges(
            agent_node,
            route_after_specialized_agent,
            edge_map,
        )

    builder.add_edge("clarification", "synthese")
    builder.add_edge("hors_perimetre", "synthese")
    builder.add_edge("synthese", END)

    checkpointer = MemorySaver() if use_checkpointer else None
    return builder.compile(checkpointer=checkpointer)


def export_mermaid_diagram(output_path: Path | None = None) -> str:
    """Génère le diagramme Mermaid du graphe compilé et l'enregistre si un chemin est fourni."""
    compiled = build_graph(use_checkpointer=False)
    mermaid_code: str = compiled.get_graph().draw_mermaid()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(mermaid_code, encoding="utf-8")
    return mermaid_code
