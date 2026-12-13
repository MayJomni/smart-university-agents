"""Interface Streamlit pour le système multi-agents universitaire ENSTAB."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from src.config import COLLECTIONS, get_settings
from src.graph import build_graph
from src.rag.vectorstore import get_chroma_client

AGENT_BADGES: dict[str, tuple[str, str]] = {
    "agent_pedagogique": ("Agent Pédagogique", "#1f77b4"),
    "agent_administratif": ("Agent Administratif", "#2ca02c"),
    "agent_orientation": ("Agent d'Orientation", "#ff7f0e"),
    "clarification": ("Clarification demandée", "#9467bd"),
    "hors_perimetre": ("Hors périmètre", "#d62728"),
}

EXAMPLE_QUESTIONS: dict[str, str] = {
    "Pédagogique (Cours IA)": "Quelle est la différence entre la régularisation L1 (Lasso) et L2 (Ridge) ?",
    "Pédagogique (SQL / BDD)": "Quelle est la différence entre WHERE et HAVING en SQL ?",
    "Administratif (Règlement)": "Quel est le seuil d'absences non justifiées entraînant l'élimination et le délai pour déposer un certificat médical ?",
    "Administratif (PFE)": "Quelle est la durée du PFE et le taux de similitude Turnitin maximal autorisé ?",
    "Orientation (Filières)": "Quelles sont les trois filières de spécialisation à l'ENSTAB et leurs modules phares ?",
    "Mixte (Orientation + Admin)": "Quels sont les débouchés de la filière TIISE et quand ont lieu les examens finaux du S2 ?",
    "Ambigu": "C'est quand la date limite exactement ?",
    "Hors périmètre": "Quelle est la météo prévue demain ?",
}


@st.cache_resource
def get_compiled_graph() -> Any:
    """Compile et met en cache le graphe LangGraph avec MemorySaver."""
    return build_graph(use_checkpointer=True)


def get_collection_counts() -> dict[str, int]:
    """Récupère le nombre de chunks indexés dans chaque collection ChromaDB."""
    counts: dict[str, int] = {}
    try:
        client = get_chroma_client()
        existing = {c.name for c in client.list_collections()}
        for domain, col_name in COLLECTIONS.items():
            if col_name in existing:
                counts[domain] = client.get_collection(col_name).count()
            else:
                counts[domain] = 0
    except Exception:
        for domain in COLLECTIONS:
            counts[domain] = -1
    return counts


def format_agent_badge(agent_choisi: str) -> str:
    """Formate le badge visuel HTML du ou des agents sollicités."""
    parts = [p.strip() for p in agent_choisi.split("+") if p.strip()]
    if not parts:
        return "<code>coordinateur</code>"
    badges: list[str] = []
    for part in parts:
        label, color = AGENT_BADGES.get(part, (part, "#555555"))
        badges.append(
            f"<span style='background:{color};color:white;padding:3px 10px;"
            f"border-radius:12px;font-size:0.82rem;font-weight:600;margin-right:6px;'>"
            f"{label}</span>"
        )
    return "".join(badges)


def render_assistant_metadata(msg: dict[str, Any]) -> None:
    """Affiche le routage, la confiance et les sources citées sous une réponse."""
    agent_choisi = msg.get("agent_choisi", "")
    intention = msg.get("intention", "")
    confiance = float(msg.get("confiance", 0.0))
    chemin = msg.get("chemin_routage", [])
    sources = msg.get("sources", [])

    st.markdown(
        f"{format_agent_badge(agent_choisi)} "
        f"<span style='color:#666;font-size:0.85rem;'>"
        f"Intention : <b>{intention}</b> · Confiance : <b>{confiance:.0%}</b>"
        f"</span>",
        unsafe_allow_html=True,
    )

    if chemin:
        route_str = " → ".join(chemin)
        st.caption(f"Chemin de routage : `{route_str}`")

    if sources:
        with st.expander(f"Sources citées ({len(sources)})", expanded=False):
            for idx, src in enumerate(sources, start=1):
                fichier = src.get("fichier", "Inconnu")
                page = src.get("page", 1)
                agent = src.get("agent", "")
                score = float(src.get("score", 0.0))
                extrait = src.get("extrait", "")
                st.markdown(
                    f"**{idx}. `{fichier}` — page {page}** "
                    f"*(agent : `{agent}`, pertinence : {score:.2f})*"
                )
                if extrait:
                    st.caption(extrait)


def init_session_state() -> None:
    """Initialise l'état Streamlit pour la session conversationnelle."""
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())[:8]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "historique" not in st.session_state:
        st.session_state.historique = []


def invoke_assistant(question: str) -> dict[str, Any]:
    """Appelle le graphe LangGraph pour une question et retourne l'état résultant."""
    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    payload = {
        "question": question,
        "historique": st.session_state.historique,
    }
    return graph.invoke(payload, config=config)


def main() -> None:
    """Point d'entrée de l'application Streamlit."""
    st.set_page_config(
        page_title="Smart University Agents — ENSTAB",
        page_icon="🎓",
        layout="wide",
    )
    init_session_state()
    settings = get_settings()

    with st.sidebar:
        st.header("🎓 Smart University Agents")
        st.caption(f"Session : `{st.session_state.thread_id}`")

        if st.button("🔄 Nouvelle conversation", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())[:8]
            st.session_state.messages = []
            st.session_state.historique = []
            st.rerun()

        st.divider()
        st.subheader("Configuration active")
        model_name = (
            settings.ollama_model if settings.llm_provider == "ollama" else settings.gemini_model
        )
        st.markdown(
            f"- **LLM** : `{settings.llm_provider}` (`{model_name}`)\n"
            f"- **Embeddings** : `{settings.embedding_model}`\n"
            f"- **ChromaDB** : `{settings.chroma_mode}`"
        )

        st.subheader("Collections vectorielles")
        counts = get_collection_counts()
        for domain, count in counts.items():
            status = f"{count} chunks" if count >= 0 else "indisponible"
            st.markdown(f"- `{COLLECTIONS[domain]}` : **{status}**")

        st.divider()
        st.subheader("Exemples rapides")
        for label, sample_q in EXAMPLE_QUESTIONS.items():
            if st.button(label, key=f"ex_{label}", use_container_width=True):
                st.session_state.pending_question = sample_q

    st.title("Assistant Universitaire Multi-Agents")
    st.markdown(
        "Posez vos questions sur les **cours & examens**, les **démarches administratives & PFE**, "
        "ou l'**orientation & les filières**. Le coordinateur route automatiquement votre demande "
        "et affiche les sources vérifiées."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_assistant_metadata(msg)

    prompt = st.chat_input("Posez votre question universitaire...")
    if not prompt and "pending_question" in st.session_state:
        prompt = st.session_state.pop("pending_question")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Routage et recherche documentaire en cours..."):
                try:
                    result = invoke_assistant(prompt)
                    answer = result.get("reponse", "Aucune réponse générée.")
                    st.session_state.historique = result.get(
                        "historique", st.session_state.historique
                    )
                    assistant_msg = {
                        "role": "assistant",
                        "content": answer,
                        "agent_choisi": result.get("agent_choisi", ""),
                        "intention": result.get("intention", ""),
                        "confiance": result.get("confiance", 0.0),
                        "chemin_routage": result.get("chemin_routage", []),
                        "sources": result.get("sources", []),
                    }
                except Exception as exc:
                    assistant_msg = {
                        "role": "assistant",
                        "content": (
                            "⚠️ Erreur lors de l'appel au modèle LLM ou à ChromaDB. "
                            f"Vérifiez votre configuration (`.env`, Ollama/Gemini) : `{exc}`"
                        ),
                        "agent_choisi": "erreur",
                        "intention": "erreur",
                        "confiance": 0.0,
                        "chemin_routage": ["coordinateur"],
                        "sources": [],
                    }

            st.markdown(assistant_msg["content"])
            render_assistant_metadata(assistant_msg)
            st.session_state.messages.append(assistant_msg)


if __name__ == "__main__":
    main()
