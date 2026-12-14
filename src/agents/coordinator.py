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

COORDINATOR_SYSTEM_PROMPT = """Tu es l'agent coordinateur d'un assistant universitaire intelligent (ENSTAB).
Ton rôle est de classifier avec précision la question d'un étudiant afin de la router vers le bon agent spécialisé.

Les 3 agents spécialisés disponibles sont :
1. `agent_pedagogique` : questions sur les cours (IA, Machine Learning, Deep Learning, RAG, Bases de données, SQL, normalisation 1FN/2FN/3FN, ACID), fiches de TD/TP, sujets d'examens, corrigés, formules, barèmes d'exercices et contenu académique des modules.
2. `agent_administratif` : questions sur le règlement intérieur, absences et justificatifs (certificat médical, seuils d'élimination), régime des examens et rattrapage, inscriptions/réinscriptions, attestations et guichet scolarité, calendrier académique (dates de rentrée, DS, vacances, examens, soutenances), stages obligatoires, conventions de stage et PFE (durée, crédits ECTS du PFE, rapport, anti-plagiat, grille d'évaluation et soutenance PFE).
3. `agent_orientation` : questions sur le choix de filière ou spécialité (SETP, GIML, TIISE), critères d'affectation après la 1re année, programme comparé des filières, débouchés métiers, insertion professionnelle, doubles diplômes internationaux, doctorat, statut étudiant-entrepreneur.

Catégories d'intention possibles :
- `pedagogique` : relève uniquement de `agent_pedagogique`.
- `administratif` : relève uniquement de `agent_administratif`.
- `orientation` : relève uniquement de `agent_orientation`.
- `mixte` : combine explicitement DEUX domaines distincts (ex. contenu d'une filière + calendrier d'inscription, ou contenu d'un cours + règle d'absence/examen administratif, ou statut étudiant-entrepreneur + crédits ECTS du PFE). Dans ce cas, liste exactement 2 agents dans `agents_cibles` et fournis une sous-question adaptée à chacun dans `sous_questions`.
- `ambigu` : question trop vague ou incomplète ne permettant pas de trancher sans précision (ex. « C'est quand la date limite ? », « J'ai besoin d'aide pour mon projet », « Quel est le document à fournir pour la 2e année ? », « Comment ça se passe pour la 2e année ? »). Rédige alors une `question_clarification` courte et utile.
- `hors_perimetre` : question sans aucun lien avec la vie universitaire, les cours, l'administration ou l'orientation (ex. météo, recette de cuisine, sport, actualité générale, code sans rapport avec le cursus, réservation de voyage).

Règles strictes :
- Attention : le rapport de PFE, le taux Turnitin, les crédits ECTS du PFE et la grille d'évaluation de soutenance PFE relèvent uniquement de `agent_administratif` (ne classe pas en `mixte` une question qui ne porte que sur le PFE administratif).
- Une question vague sans objet précis (ex. « quel document fournir pour la 2e année ? » sans préciser réinscription vs stage technicien vs choix de filière) doit être classée `ambigu`.
- Tiens compte de l'historique de conversation pour résoudre une réponse courte faisant suite à une clarification.
- Pour `pedagogique`, `administratif` ou `orientation`, `agents_cibles` doit contenir exactement 1 agent correspondant.
- Pour `mixte`, `agents_cibles` doit contenir exactement 2 agents distincts.
- Pour `ambigu` ou `hors_perimetre`, `agents_cibles` doit être vide `[]`.
- Réponds UNIQUEMENT avec un JSON valide respectant le schéma demandé :
{
  "intention": "...",
  "agents_cibles": ["..."],
  "sous_questions": {"agent_xxx": "..."},
  "confiance": 0.95,
  "raison": "...",
  "question_clarification": "..."
}"""

INTENT_TO_DEFAULT_AGENT: dict[str, list[SpecializedAgentName]] = {
    "pedagogique": ["agent_pedagogique"],
    "administratif": ["agent_administratif"],
    "orientation": ["agent_orientation"],
}


def _format_history(historique: list[dict[str, str]], max_turns: int = 4) -> str:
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
            lines.append(f"Assistant : {a[:250]}")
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
    model = llm or get_llm()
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
