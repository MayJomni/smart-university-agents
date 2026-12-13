"""Script d'évaluation automatisée sur les 30 questions étiquetées.

Usage :
    python -m src.evaluate
    python -m src.evaluate --questions eval/questions.json --output eval/report.md
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import get_logger, log_event
from src.graph import build_graph

logger = get_logger(__name__)

INTENTS_ORDER = [
    "pedagogique",
    "administratif",
    "orientation",
    "mixte",
    "ambigu",
    "hors_perimetre",
]


def load_eval_dataset(path: Path) -> list[dict[str, Any]]:
    """Charge le fichier JSON des questions étiquetées."""
    return json.loads(path.read_text(encoding="utf-8"))


def _check_source_grounded(
    predicted_sources: list[dict[str, Any]],
    expected_sources: list[str],
    answer: str,
) -> bool:
    """Vérifie si la réponse RAG est ancrée dans les sources attendues et citées."""
    if not expected_sources:
        return True
    retrieved_files = {str(s.get("fichier", "")) for s in predicted_sources}
    if not retrieved_files:
        return False
    matches_expected = any(exp in retrieved_files for exp in expected_sources)
    cites_in_text = any(fname in answer for fname in retrieved_files)
    return matches_expected and cites_in_text


def _format_confusion_matrix_md(
    confusion: dict[tuple[str, str], int],
    labels: list[str],
) -> str:
    """Formate la matrice de confusion en tableau Markdown."""
    header = "| Attendu \\\\ Prédit | " + " | ".join(labels) + " |"
    sep = "|---" * (len(labels) + 1) + "|"
    rows = [header, sep]
    for expected in labels:
        counts = [str(confusion.get((expected, pred), 0)) for pred in labels]
        rows.append(f"| **{expected}** | " + " | ".join(counts) + " |")
    return "\n".join(rows)


def evaluate_dataset(
    questions: list[dict[str, Any]],
    graph: Any | None = None,
) -> dict[str, Any]:
    """Exécute l'évaluation complète et calcule toutes les métriques."""
    compiled = graph or build_graph(use_checkpointer=False)
    results: list[dict[str, Any]] = []
    confusion: Counter[tuple[str, str]] = Counter()

    routing_correct = 0
    rag_total = 0
    rag_grounded = 0
    refusal_total = 0
    refusal_correct = 0
    latencies: list[float] = []

    for item in questions:
        qid = item["id"]
        question = item["question"]
        expected_intent = item["expected_intent"]
        expected_agents = set(item.get("expected_agents", []))
        expected_sources = item.get("expected_sources", [])

        t0 = time.perf_counter()
        state = compiled.invoke({"question": question, "historique": []})
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        pred_intent = state.get("intention", "ambigu")
        pred_agents = set(state.get("agents_cibles", []))
        answer = state.get("reponse", "")
        sources = state.get("sources", [])

        confusion[(expected_intent, pred_intent)] += 1

        is_intent_ok = pred_intent == expected_intent
        is_agents_ok = (pred_agents == expected_agents) if expected_agents else True
        is_routing_ok = is_intent_ok and is_agents_ok
        if is_routing_ok:
            routing_correct += 1

        grounded: bool | None = None
        if expected_intent in {"pedagogique", "administratif", "orientation", "mixte"}:
            rag_total += 1
            grounded = _check_source_grounded(sources, expected_sources, answer)
            if grounded:
                rag_grounded += 1

        refusal_ok: bool | None = None
        if expected_intent in {"ambigu", "hors_perimetre"}:
            refusal_total += 1
            refusal_ok = pred_intent == expected_intent and len(sources) == 0
            if refusal_ok:
                refusal_correct += 1

        results.append(
            {
                "id": qid,
                "question": question,
                "expected_intent": expected_intent,
                "predicted_intent": pred_intent,
                "expected_agents": sorted(expected_agents),
                "predicted_agents": sorted(pred_agents),
                "routing_ok": is_routing_ok,
                "grounded": grounded,
                "refusal_ok": refusal_ok,
                "sources_found": sorted({str(s.get("fichier", "")) for s in sources}),
                "latency_s": round(elapsed, 3),
            }
        )
        log_event(
            logger,
            20,
            "Question évaluée",
            id=qid,
            expected=expected_intent,
            predicted=pred_intent,
            routing_ok=is_routing_ok,
            latency_s=round(elapsed, 3),
        )

    total = len(questions)
    metrics = {
        "total_questions": total,
        "routing_accuracy": round(routing_correct / total, 4) if total else 0.0,
        "routing_correct_count": routing_correct,
        "grounded_rate": round(rag_grounded / rag_total, 4) if rag_total else 0.0,
        "rag_grounded_count": rag_grounded,
        "rag_total": rag_total,
        "refusal_accuracy": round(refusal_correct / refusal_total, 4) if refusal_total else 0.0,
        "refusal_correct_count": refusal_correct,
        "refusal_total": refusal_total,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "confusion_matrix": {f"{k[0]}->{k[1]}": v for k, v in confusion.items()},
        "confusion_counter": dict(confusion),
        "details": results,
    }
    return metrics


def generate_markdown_report(metrics: dict[str, Any], output_path: Path) -> str:
    """Génère le rapport Markdown complet de l'évaluation."""
    confusion_counter = {tuple(k.split("->")): v for k, v in metrics["confusion_matrix"].items()}
    matrix_md = _format_confusion_matrix_md(confusion_counter, INTENTS_ORDER)

    lines = [
        "# Rapport d'Évaluation — Smart University Agents",
        "",
        "## 1. Synthèse des métriques",
        "",
        "| Métrique | Résultat | Cible |",
        "|---|---|---|",
        f"| Questions évaluées | **{metrics['total_questions']}** | 30 |",
        f"| Précision du routage | **{metrics['routing_accuracy']:.1%}** ({metrics['routing_correct_count']}/{metrics['total_questions']}) | >= 90.0% |",
        f"| Taux de réponses ancrées dans les sources | **{metrics['grounded_rate']:.1%}** ({metrics['rag_grounded_count']}/{metrics['rag_total']}) | >= 90.0% |",
        f"| Taux de refus / clarifications corrects | **{metrics['refusal_accuracy']:.1%}** ({metrics['refusal_correct_count']}/{metrics['refusal_total']}) | >= 90.0% |",
        f"| Latence moyenne par requête | **{metrics['avg_latency_s']:.3f} s** | - |",
        "",
        "## 2. Matrice de confusion (Intention attendue vs prédite)",
        "",
        matrix_md,
        "",
        "## 3. Détail par question",
        "",
        "| ID | Attendu | Prédit | Routage | Ancrage | Latence (s) | Sources |",
        "|---|---|---|---|---|---|---|",
    ]

    for row in metrics["details"]:
        route_icon = "OK" if row["routing_ok"] else "KO"
        if row["grounded"] is True:
            ground_str = "OK"
        elif row["grounded"] is False:
            ground_str = "KO"
        else:
            ground_str = "N/A"
        src_str = ", ".join(row["sources_found"]) if row["sources_found"] else "-"
        lines.append(
            f"| {row['id']} | `{row['expected_intent']}` | `{row['predicted_intent']}` | "
            f"{route_icon} | {ground_str} | {row['latency_s']:.3f} | {src_str} |"
        )

    report = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    """Point d'entrée CLI pour `python -m src.evaluate`."""
    parser = argparse.ArgumentParser(description="Évaluation du système multi-agents.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("eval/questions.json"),
        help="Chemin du jeu de test JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/report.md"),
        help="Chemin du rapport Markdown généré.",
    )
    args = parser.parse_args()

    dataset = load_eval_dataset(args.questions)
    metrics = evaluate_dataset(dataset)
    generate_markdown_report(metrics, args.output)

    print("\n=== Résultats d'évaluation ===")
    print(f"Précision routage     : {metrics['routing_accuracy']:.1%}")
    print(f"Ancrage sources (RAG) : {metrics['grounded_rate']:.1%}")
    print(f"Refus/clarifications  : {metrics['refusal_accuracy']:.1%}")
    print(f"Latence moyenne       : {metrics['avg_latency_s']:.3f} s")
    print(f"Rapport écrit dans    : {args.output}")


if __name__ == "__main__":
    main()
