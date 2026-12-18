"""Interface Streamlit pour le système multi-agents universitaire ENSTAB."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from src.config import COLLECTIONS, get_settings
from src.graph import build_graph
from src.rag.embeddings import get_embeddings
from src.rag.health import check_system_health
from src.rag.retriever import RetrievedDocument, retrieve_documents

AGENT_BADGES: dict[str, tuple[str, str]] = {
    "agent_pedagogique": ("Agent Pédagogique", "#1f77b4"),
    "agent_administratif": ("Agent Administratif", "#2ca02c"),
    "agent_orientation": ("Agent d'Orientation", "#ff7f0e"),
    "clarification": ("Clarification demandée", "#9467bd"),
    "hors_perimetre": ("Hors périmètre", "#d62728"),
    "apercu_rag": ("Aperçu RAG (sans LLM)", "#17a2b8"),
}

DOC_TYPE_OPTIONS = [
    "Tous",
    "cours",
    "td",
    "examen",
    "reglement",
    "calendrier",
    "stage_pfe",
    "catalogue_filieres",
    "debouches",
]

EXAMPLE_QUESTIONS: dict[str, str] = {
    "Orientation (École & Clubs)": "Quels sont les départements, les filières et les clubs étudiants de l'ENSTAB ?",
    "Pédagogique (IoT & RTOS)": "Quelle est la différence entre I2C, SPI et CAN, et quel est le rôle d'un Mutex sous FreeRTOS ?",
    "Pédagogique (Cours IA)": "Quelle est la différence entre la régularisation L1 (Lasso) et L2 (Ridge) ?",
    "Administratif (Campus & Services)": "Comment accéder au campus de Borj Cédria et quels sont les horaires de la bibliothèque et du guichet scolarité ?",
    "Administratif (Règlement)": "Quel est le seuil d'absences non justifiées entraînant l'élimination et le délai pour déposer un certificat médical ?",
    "Administratif (PFE)": "Quelle est la durée du PFE et le taux de similitude Turnitin maximal autorisé ?",
    "Mixte (Orientation + Admin)": "Quels sont les débouchés de la filière TIISE et quand ont lieu les examens finaux du S2 ?",
    "Ambigu": "C'est quand la date limite exactement ?",
    "Hors périmètre": "Quelle est la météo prévue demain ?",
}


@st.cache_resource
def get_compiled_graph() -> Any:
    """Compile le graphe LangGraph et préchauffe les embeddings pour réduire la latence."""
    get_embeddings()
    return build_graph(use_checkpointer=True)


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


def format_conversation_markdown(messages: list[dict[str, Any]], thread_id: str) -> str:
    """Exporte l'historique courant de la session au format Markdown."""
    lines = [f"# Conversation Smart University Agents (Session `{thread_id}`)", ""]
    for msg in messages:
        role_label = "Étudiant" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role_label}")
        lines.append(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            lines.append("")
            lines.append("**Sources citées :**")
            for src in msg["sources"]:
                lines.append(
                    f"- `{src.get('fichier')}` (p. {src.get('page')}, score {src.get('score', 0.0):.2f})"
                )
        lines.append("")
    return "\n".join(lines)


def run_rag_preview(
    question: str,
    domain_choice: str = "Auto",
    doc_type_filter: str = "Tous",
) -> dict[str, Any]:
    """Exécute un aperçu RAG direct sur ChromaDB sans appeler de LLM."""
    filters = {"doc_type": doc_type_filter} if doc_type_filter != "Tous" else None
    domains = list(COLLECTIONS.keys()) if domain_choice == "Auto" else [domain_choice]

    best_domain = domains[0]
    best_docs: list[RetrievedDocument] = []
    best_top_score = -1.0

    for dom in domains:
        hits = retrieve_documents(domain=dom, query=question, filters=filters)
        top_score = hits[0].score if hits else 0.0
        if top_score > best_top_score:
            best_top_score = top_score
            best_domain = dom
            best_docs = hits

    agent_key = f"agent_{best_domain}"
    if not best_docs:
        return {
            "reponse": (
                "Aucun extrait pertinent trouvé dans ChromaDB pour ces critères "
                "(vérifiez le filtre de type de document ou l'indexation)."
            ),
            "agent_choisi": "apercu_rag",
            "intention": best_domain,
            "confiance": 0.0,
            "chemin_routage": ["apercu_rag", agent_key],
            "sources": [],
        }

    excerpts = "\n\n".join(
        f"**Extrait {idx} — `{d.source_file}` (p. {d.page}, score `{d.score:.2f}`)**\n> {d.content}"
        for idx, d in enumerate(best_docs[:3], start=1)
    )
    answer = f"*(Mode Aperçu RAG sans LLM — collection `{COLLECTIONS[best_domain]}`)*\n\n{excerpts}"
    sources = [
        {
            "fichier": d.source_file,
            "page": d.page,
            "agent": agent_key,
            "extrait": d.content[:240] + ("..." if len(d.content) > 240 else ""),
            "score": d.score,
        }
        for d in best_docs
    ]
    return {
        "reponse": answer,
        "agent_choisi": f"apercu_rag + {agent_key}",
        "intention": best_domain,
        "confiance": round(best_top_score, 3),
        "chemin_routage": ["apercu_rag", agent_key],
        "sources": sources,
    }


def render_assistant_metadata(msg: dict[str, Any]) -> None:
    """Affiche le routage, la confiance et les sources citées sous une réponse."""
    agent_choisi = msg.get("agent_choisi", "")
    intention = msg.get("intention", "")
    confiance = float(msg.get("confiance", 0.0))
    chemin = msg.get("chemin_routage", [])
    sources = msg.get("sources", [])

    latency_s = msg.get("latency_s")
    latency_html = (
        f" · Temps : <b>{latency_s:.1f} s</b>" if isinstance(latency_s, (int, float)) else ""
    )
    st.markdown(
        f"{format_agent_badge(agent_choisi)} "
        f"<span style='color:#666;font-size:0.85rem;'>"
        f"Intention : <b>{intention}</b> · Confiance : <b>{confiance:.0%}</b>{latency_html}"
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
                    clean_excerpt = " ".join(
                        line.lstrip("# ").strip() for line in extrait.splitlines() if line.strip()
                    )
                    st.caption(clean_excerpt)


def init_session_state() -> None:
    """Initialise l'état Streamlit pour la session conversationnelle."""
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())[:8]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "historique" not in st.session_state:
        st.session_state.historique = []


NODE_LABELS: dict[str, str] = {
    "coordinateur": "Analyse de l'intention (Coordinateur)",
    "agent_pedagogique": "Recherche & synthèse — Agent Pédagogique",
    "agent_administratif": "Recherche & synthèse — Agent Administratif",
    "agent_orientation": "Recherche & synthèse — Agent d'Orientation",
    "clarification": "Préparation de la demande de clarification",
    "hors_perimetre": "Vérification du périmètre universitaire",
    "synthese": "Consolidation de la réponse et des sources",
}


def invoke_assistant(
    question: str,
    doc_type_filter: str = "Tous",
    status_container: Any | None = None,
) -> dict[str, Any]:
    """Exécute le graphe LangGraph en flux continu et remonte l'avancement nœud par nœud."""
    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    filters = {"doc_type": doc_type_filter} if doc_type_filter != "Tous" else {}
    payload = {
        "question": question,
        "historique": st.session_state.historique,
        "filtres_metadata": filters,
    }
    if status_container is None:
        return graph.invoke(payload, config=config)

    for chunk in graph.stream(payload, config=config, stream_mode="updates"):
        for node_name in chunk:
            label = NODE_LABELS.get(node_name, node_name)
            status_container.write(f"✓ {label}")

    snapshot = graph.get_state(config)
    return dict(snapshot.values)


def render_architecture_tab(health: dict[str, Any]) -> None:
    """Affiche l'architecture multi-agents, les métriques ChromaDB et les rapports d'évaluation."""
    st.subheader("État des collections vectorielles ChromaDB")
    counts = health["chroma"]["collections"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Agent Pédagogique", f"{counts.get('pedagogique', 0)} chunks")
    col2.metric("Agent Administratif", f"{counts.get('administratif', 0)} chunks")
    col3.metric("Agent d'Orientation", f"{counts.get('orientation', 0)} chunks")

    st.subheader("Graphe d'orchestration LangGraph")
    graph_path = Path("docs/graph.mmd")
    if graph_path.exists():
        st.code(graph_path.read_text(encoding="utf-8"), language="mermaid")

    eval_report = Path("eval/report.md")
    retrieval_report = Path("eval/retrieval_report.md")
    if eval_report.exists():
        st.subheader("Rapport d'évaluation complet (LLM + RAG)")
        st.markdown(eval_report.read_text(encoding="utf-8"))
    elif retrieval_report.exists():
        st.subheader("Benchmark réel de la couche Retrieval (ChromaDB)")
        st.markdown(retrieval_report.read_text(encoding="utf-8"))


def main() -> None:
    """Point d'entrée de l'application Streamlit."""
    st.set_page_config(
        page_title="Smart University Agents — ENSTAB",
        page_icon="🎓",
        layout="wide",
    )
    init_session_state()
    settings = get_settings()
    health = check_system_health(settings)
    llm_ready = bool(health["llm"]["ready"])

    with st.sidebar:
        st.header("🎓 Smart University Agents")
        st.caption(f"Session : `{st.session_state.thread_id}`")

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🔄 Reset", use_container_width=True):
                st.session_state.thread_id = str(uuid.uuid4())[:8]
                st.session_state.messages = []
                st.session_state.historique = []
                st.rerun()
        with col_btn2:
            md_export = format_conversation_markdown(
                st.session_state.messages, st.session_state.thread_id
            )
            st.download_button(
                "📥 Export",
                data=md_export,
                file_name=f"session_{st.session_state.thread_id}.md",
                mime="text/markdown",
                use_container_width=True,
                disabled=len(st.session_state.messages) == 0,
            )

        st.divider()
        st.subheader("Diagnostic système")
        llm_badge = "🟢 Prêt" if llm_ready else "🟠 Hors ligne"
        st.markdown(f"- **LLM** ({llm_badge}) : {health['llm']['detail']}")
        chroma_badge = "🟢 Prêt" if health["chroma"]["ready"] else "🔴 Erreur"
        st.markdown(
            f"- **ChromaDB** ({chroma_badge}) : **{health['chroma']['total_chunks']} chunks**\n"
            f"- **Embeddings** : `{settings.embedding_model}`"
        )

        mode_options = ["Multi-Agents LangGraph (LLM)", "Aperçu RAG (sans LLM)"]
        default_idx = 0 if llm_ready else 1
        exec_mode = st.radio(
            "Mode d'exécution",
            options=mode_options,
            index=default_idx,
            help="Utilisez « Aperçu RAG » pour tester la recherche ChromaDB même sans Ollama/Gemini.",
        )

        preview_domain = "Auto"
        if exec_mode == "Aperçu RAG (sans LLM)":
            preview_domain = st.selectbox(
                "Collection cible",
                options=["Auto", "pedagogique", "administratif", "orientation"],
            )

        doc_type_filter = st.selectbox(
            "Filtre métadonnées (doc_type)",
            options=DOC_TYPE_OPTIONS,
        )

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

    tab_chat, tab_arch = st.tabs(["💬 Assistant Conversationnel", "🏗️ Architecture & Évaluation"])

    with tab_arch:
        render_architecture_tab(health)

    with tab_chat:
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
                t0 = time.perf_counter()
                try:
                    if exec_mode == "Aperçu RAG (sans LLM)":
                        with st.spinner("Recherche documentaire ChromaDB en cours..."):
                            result = run_rag_preview(
                                prompt,
                                domain_choice=preview_domain,
                                doc_type_filter=doc_type_filter,
                            )
                    else:
                        with st.status(
                            "Traitement multi-agents en cours...", expanded=True
                        ) as status:
                            result = invoke_assistant(
                                prompt,
                                doc_type_filter=doc_type_filter,
                                status_container=status,
                            )
                            st.session_state.historique = result.get(
                                "historique", st.session_state.historique
                            )
                            status.update(
                                label="Réponse générée",
                                state="complete",
                                expanded=False,
                            )

                    elapsed_s = round(time.perf_counter() - t0, 2)
                    assistant_msg = {
                        "role": "assistant",
                        "content": result.get("reponse", "Aucune réponse générée."),
                        "agent_choisi": result.get("agent_choisi", ""),
                        "intention": result.get("intention", ""),
                        "confiance": result.get("confiance", 0.0),
                        "chemin_routage": result.get("chemin_routage", []),
                        "sources": result.get("sources", []),
                        "latency_s": elapsed_s,
                    }
                except Exception as exc:
                    assistant_msg = {
                        "role": "assistant",
                        "content": (
                            "⚠️ Erreur lors de l'appel au modèle LLM ou à ChromaDB. "
                            f"Basculez sur **Aperçu RAG (sans LLM)** dans la barre latérale ou "
                            f"vérifiez `.env` (Ollama / Gemini) : `{exc}`"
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
