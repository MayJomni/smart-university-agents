"""Tests du jeu de 30 questions et du moteur d'évaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.evaluate import evaluate_dataset, generate_markdown_report, load_eval_dataset


class MockEvalGraph:
    """Graphe factice simulant une exécution complète sur les 30 questions."""

    def __init__(self, expected_by_q: dict[str, dict[str, Any]]) -> None:
        self._map = expected_by_q

    def invoke(self, payload: dict[str, Any], config: Any = None) -> dict[str, Any]:
        q = payload["question"]
        item = self._map[q]
        intent = item["expected_intent"]
        agents = item["expected_agents"]
        sources = [
            {"fichier": fname, "page": 1, "agent": agents[0] if agents else "", "score": 0.9}
            for fname in item.get("expected_sources", [])
        ]
        answer = "Réponse sourcée : " + ", ".join(item.get("expected_sources", []))
        return {
            "intention": intent,
            "agents_cibles": agents,
            "reponse": answer,
            "sources": sources,
        }


def test_eval_dataset_has_30_labeled_questions() -> None:
    """Vérifie que eval/questions.json contient bien 30 questions couvrant tous les cas."""
    dataset = load_eval_dataset(Path("eval/questions.json"))
    assert len(dataset) == 30
    intents = {item["expected_intent"] for item in dataset}
    assert intents == {
        "pedagogique",
        "administratif",
        "orientation",
        "mixte",
        "ambigu",
        "hors_perimetre",
    }


def test_evaluation_metrics_and_report(tmp_path: Path) -> None:
    """Vérifie le calcul des métriques et la génération du rapport Markdown."""
    dataset = load_eval_dataset(Path("eval/questions.json"))
    expected_by_q = {item["question"]: item for item in dataset}
    metrics = evaluate_dataset(dataset, graph=MockEvalGraph(expected_by_q))

    assert metrics["total_questions"] == 30
    assert metrics["routing_accuracy"] == 1.0
    assert metrics["grounded_rate"] == 1.0
    assert metrics["refusal_accuracy"] == 1.0

    report_path = tmp_path / "report.md"
    report = generate_markdown_report(metrics, report_path)
    assert report_path.exists()
    assert "100.0%" in report
    assert "Matrice de confusion" in report
