"""Agents spécialisés RAG (pédagogique, administratif, orientation) sans logique dupliquée."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_logger, log_event
from src.rag.llm import get_llm
from src.rag.retriever import RetrievedDocument, retrieve_documents
from src.state import AgentState

logger = get_logger(__name__)

INSUFFICIENT_CONTEXT_MESSAGE = (
    "Je ne sais pas : les documents disponibles dans ma base ne contiennent pas "
    "d'information suffisamment pertinente pour répondre avec certitude à cette question."
)

AGENT_ROLES: dict[str, dict[str, str]] = {
    "agent_pedagogique": {
        "domain": "pedagogique",
        "title": "Agent Pédagogique",
        "scope": "les cours (IA, ML, BDD/SQL, Systèmes Embarqués/IoT, Tronc commun TA), TD, TP et examens de l'ENSTAB",
    },
    "agent_administratif": {
        "domain": "administratif",
        "title": "Agent Administratif",
        "scope": "le règlement intérieur, les inscriptions, le calendrier académique, les stages, le PFE et les services campus de l'ENSTAB",
    },
    "agent_orientation": {
        "domain": "orientation",
        "title": "Agent d'Orientation",
        "scope": "la présentation de l'ENSTAB, les départements, filières (SETP, GIML/SIC, TIISE/EAN), clubs, doubles diplômes et débouchés",
    },
}

RAG_SYSTEM_TEMPLATE = """Tu es l'{title} de l'ENSTAB ({scope}).
Règles strictes :
1. Réponds UNIQUEMENT à partir des extraits fournis ci-dessous (zéro invention).
2. Si une information manque, réponds explicitement « Je ne sais pas » pour la partie manquante.
3. Cite obligatoirement le fichier et la page au format `[nom_fichier.ext, p. X]`.
4. Réponds de façon claire, structurée et concise dans la langue de la question."""


def _format_context(docs: list[RetrievedDocument]) -> str:
    """Formate les documents récupérés pour le prompt RAG."""
    blocks: list[str] = []
    for doc in docs:
        blocks.append(
            f"[Source: {doc.source_file}, p. {doc.page} | "
            f"Type: {doc.doc_type} | Score: {doc.score:.2f}]\n{doc.content}"
        )
    return "\n\n---\n\n".join(blocks)


def run_rag_agent(
    agent_name: str,
    state: AgentState,
    llm: BaseChatModel | None = None,
    vectorstore: Any | None = None,
) -> dict[str, Any]:
    """Exécute un agent RAG spécialisé et met à jour l'état partagé LangGraph."""
    role = AGENT_ROLES[agent_name]
    domain = role["domain"]
    sous_questions = state.get("sous_questions", {})
    query = sous_questions.get(agent_name) or state["question"]

    docs = retrieve_documents(
        domain=domain,
        query=query,
        filters=state.get("filtres_metadata") or None,
        vectorstore=vectorstore,
    )

    executed = [*state.get("agents_executes", []), agent_name]
    chemin = [*state.get("chemin_routage", []), agent_name]
    reponses_partielles = dict(state.get("reponses_partielles", {}))
    existing_docs = list(state.get("documents_recuperes", []))
    existing_sources = list(state.get("sources", []))

    if not docs:
        log_event(
            logger,
            20,
            "Contexte insuffisant pour l'agent RAG",
            agent=agent_name,
            domain=domain,
        )
        reponses_partielles[agent_name] = INSUFFICIENT_CONTEXT_MESSAGE
        return {
            "agents_executes": executed,
            "chemin_routage": chemin,
            "reponses_partielles": reponses_partielles,
            "documents_recuperes": existing_docs,
            "sources": existing_sources,
        }

    context_str = _format_context(docs)
    system_prompt = RAG_SYSTEM_TEMPLATE.format(title=role["title"], scope=role["scope"])
    user_prompt = (
        f"Question de l'étudiant : {query}\n\nExtraits documentaires vérifiés :\n{context_str}"
    )

    model = llm or get_llm()
    ai_msg = model.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    answer = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
    answer = answer.strip()

    # Garantit l'affichage explicite d'au moins les citations vérifiées si le LLM les a omises
    if "je ne sais pas" not in answer.lower() and not any(d.source_file in answer for d in docs):
        citations = ", ".join(dict.fromkeys(f"[{d.source_file}, p. {d.page}]" for d in docs))
        answer = f"{answer}\n\n*Sources : {citations}*"

    new_doc_dicts = [d.model_dump() for d in docs]
    new_sources = [
        {
            "fichier": d.source_file,
            "page": d.page,
            "agent": agent_name,
            "extrait": d.content[:240] + ("..." if len(d.content) > 240 else ""),
            "score": d.score,
        }
        for d in docs
    ]

    reponses_partielles[agent_name] = answer
    log_event(
        logger,
        20,
        "Réponse générée par l'agent RAG",
        agent=agent_name,
        sources_count=len(new_sources),
    )

    return {
        "agents_executes": executed,
        "chemin_routage": chemin,
        "reponses_partielles": reponses_partielles,
        "documents_recuperes": [*existing_docs, *new_doc_dicts],
        "sources": [*existing_sources, *new_sources],
    }


def agent_pedagogique_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
    vectorstore: Any | None = None,
) -> dict[str, Any]:
    """Nœud LangGraph de l'agent pédagogique."""
    return run_rag_agent("agent_pedagogique", state=state, llm=llm, vectorstore=vectorstore)


def agent_administratif_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
    vectorstore: Any | None = None,
) -> dict[str, Any]:
    """Nœud LangGraph de l'agent administratif."""
    return run_rag_agent("agent_administratif", state=state, llm=llm, vectorstore=vectorstore)


def agent_orientation_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
    vectorstore: Any | None = None,
) -> dict[str, Any]:
    """Nœud LangGraph de l'agent d'orientation."""
    return run_rag_agent("agent_orientation", state=state, llm=llm, vectorstore=vectorstore)
