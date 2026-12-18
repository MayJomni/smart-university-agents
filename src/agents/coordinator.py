"""Agent coordinateur : classification d'intention structurée et routage."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_logger, log_event
from src.rag.llm import get_llm
from src.state import AgentState, IntentClassification, SpecializedAgentName

logger = get_logger(__name__)

COORDINATOR_SYSTEM_PROMPT = """Tu es l'agent coordinateur d'un assistant universitaire (ENSTAB Borj Cédria).
Classifie la question de l'étudiant et route-la vers le bon agent spécialisé.

Agents disponibles :
1. `agent_pedagogique` : cours (IA, ML, Deep Learning, RAG, BDD/SQL, Systèmes Embarqués, RTOS/FreeRTOS, IoT/MQTT/LoRaWAN, Tronc commun TA S1-S6), TD/TP, examens, corrigés, ECTS des modules, ENT/Moodle.
2. `agent_administratif` : règlement intérieur, absences/certificat médical (48h), seuils d'élimination, rattrapage, inscriptions (`inscription.tn`), attestations, guichet scolarité, calendrier académique (DS, examens, vacances), stages obligatoires, PFE (durée, 30 ECTS, Turnitin, soutenance), transport campus (train SNCFT Borj Cédria), foyer/restaurant ONOU, bibliothèque, contacts services ENSTAB.
3. `agent_orientation` : présentation ENSTAB (Technopole Borj Cédria, Université de Carthage, admission concours national), départements, filières/options (SETP, GIML/SIC, TIISE/EAN), mastère 2I2T, débouchés métiers, insertion, doubles diplômes (THI Allemagne, France, Canada, Erasmus+), doctorat, clubs étudiants (IEEE, Junior ENSTAPRISE, Enactus, Electronix, Aéromodélisme, ACM/GDSC), statut étudiant-entrepreneur.

Intentions :
- `pedagogique` | `administratif` | `orientation` : 1 agent dans `agents_cibles`.
- `mixte` : combine explicitement 2 domaines distincts -> 2 agents dans `agents_cibles` + `sous_questions` adaptées.
- `ambigu` : question trop vague sans objet précis (ex. « C'est quand la date limite ? », « Quel document fournir pour la 2e année ? », « Besoin d'aide pour mon projet ») -> `agents_cibles: []` + `question_clarification` courte.
- `hors_perimetre` : sans lien avec l'université (météo, cuisine, sport, voyage) -> `agents_cibles: []`.

Règles :
- PFE administratif (rapport, Turnitin, crédits ECTS du PFE, grille de soutenance) = uniquement `agent_administratif`.
- Utilise l'historique récent pour résoudre une réponse courte après clarification.
- Réponds UNIQUEMENT en JSON valide :
{"intention":"...","agents_cibles":["..."],"sous_questions":{"agent_xxx":"..."},"confiance":0.95,"raison":"...","question_clarification":"..."}"""

INTENT_TO_DEFAULT_AGENT: dict[str, list[SpecializedAgentName]] = {
    "pedagogique": ["agent_pedagogique"],
    "administratif": ["agent_administratif"],
    "orientation": ["agent_orientation"],
}


def _format_history(historique: list[dict[str, str]], max_turns: int = 3) -> str:
    """Formate les derniers échanges pour contextualiser le routage."""
    if not historique:
        return "Aucun historique précédent."
    recent = historique[-max_turns:]
    lines: list[str] = []
    for turn in recent:
        q = turn.get("question", "").strip()
        a = turn.get("reponse", "").strip()
        if q:
            lines.append(f"Étudiant : {q}")
        if a:
            lines.append(f"Assistant : {a[:160]}")
    return "\n".join(lines) if lines else "Aucun historique précédent."


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extrait un objet JSON depuis une réponse textuelle (fallback pour modèles sans tool-calling)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _normalize_classification(result: IntentClassification, question: str) -> IntentClassification:
    """Garantit la cohérence entre `intention` et `agents_cibles`."""
    if result.intention in INTENT_TO_DEFAULT_AGENT:
        result.agents_cibles = INTENT_TO_DEFAULT_AGENT[result.intention]
        agent = result.agents_cibles[0]
        # Pour une intention simple, on conserve la question originale intacte pour préserver les mots-clés RAG
        result.sous_questions = {agent: question}
    elif result.intention == "mixte":
        deduped: list[SpecializedAgentName] = []
        for agent in result.agents_cibles:
            if agent not in deduped:
                deduped.append(agent)
        result.agents_cibles = deduped[:2]
        if len(result.agents_cibles) == 1:
            single = result.agents_cibles[0]
            result.intention = single.replace("agent_", "")  # type: ignore[assignment]
        elif len(result.agents_cibles) == 0:
            result.intention = "ambigu"
    else:
        result.agents_cibles = []
        result.sous_questions = {}

    return result


def classify_intent(
    question: str,
    historique: list[dict[str, str]] | None = None,
    llm: BaseChatModel | None = None,
) -> IntentClassification:
    """Classifie l'intention d'une question via sortie structurée (avec repli JSON)."""
    model = llm or get_llm(max_tokens=160)
    history_text = _format_history(historique or [])
    user_prompt = (
        f"Historique récent :\n{history_text}\n\nNouvelle question de l'étudiant :\n{question}"
    )
    messages = [
        SystemMessage(content=COORDINATOR_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    try:
        structured_llm = model.with_structured_output(IntentClassification)
        raw_result = structured_llm.invoke(messages)
        if isinstance(raw_result, IntentClassification):
            return _normalize_classification(raw_result, question)
        if isinstance(raw_result, dict):
            parsed = IntentClassification.model_validate(raw_result)
            return _normalize_classification(parsed, question)
    except Exception as exc:
        log_event(
            logger,
            30,
            "with_structured_output indisponible, repli sur parsing JSON",
            error=str(exc),
        )

    response = model.invoke(messages)
    content = response.content if isinstance(response.content, str) else str(response.content)
    payload = _extract_json_payload(content)
    parsed = IntentClassification.model_validate(payload)
    return _normalize_classification(parsed, question)


def coordinator_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Nœud coordinateur LangGraph : analyse l'intention et prépare le routage."""
    question = state["question"]
    historique = state.get("historique", [])
    classification = classify_intent(question=question, historique=historique, llm=llm)

    if classification.intention == "mixte":
        agent_label = " + ".join(classification.agents_cibles)
    elif classification.agents_cibles:
        agent_label = classification.agents_cibles[0]
    else:
        agent_label = classification.intention

    log_event(
        logger,
        20,
        "Décision du coordinateur",
        intention=classification.intention,
        agents_cibles=classification.agents_cibles,
        confiance=classification.confiance,
    )

    caller_filters = dict(state.get("filtres_metadata") or {})

    return {
        "intention": classification.intention,
        "agent_choisi": agent_label,
        "agents_cibles": list(classification.agents_cibles),
        "agents_executes": [],
        "sous_questions": dict(classification.sous_questions),
        "reponses_partielles": {},
        "documents_recuperes": [],
        "sources": [],
        "confiance": classification.confiance,
        "question_clarification": classification.question_clarification,
        "raison_routage": classification.raison,
        "chemin_routage": ["coordinateur"],
        "filtres_metadata": caller_filters,
    }
