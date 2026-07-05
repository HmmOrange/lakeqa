from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


def _normalize_exact(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def evaluate_submission(questions_path: Path, submission_path: Path) -> dict[str, Any]:
    """Evaluation-only boundary: this is the sole module that reads labels."""
    with questions_path.open("r", encoding="utf-8-sig", newline="") as handle:
        truth_rows = list(csv.DictReader(handle))
    with submission_path.open("r", encoding="utf-8", newline="") as handle:
        prediction_rows = list(csv.DictReader(handle))
    predictions = {row["id"]: row for row in prediction_rows}
    exact_total = 0
    exact_correct = 0
    evidence_total = 0
    evidence_exact = 0
    details = []
    for truth in truth_rows:
        row_id = truth.get("id", truth.get("STT", ""))
        predicted = predictions.get(row_id)
        if predicted is None:
            details.append({"id": row_id, "status": "missing"})
            continue
        answer_type = truth.get("Answer Type", truth.get("answer_type", "")).casefold()
        groundtruth = truth.get("Groundtruth", truth.get("groundtruth", ""))
        answer_match = None
        if answer_type == "exact_match":
            exact_total += 1
            answer_match = _normalize_exact(predicted["answer"]) == _normalize_exact(groundtruth)
            exact_correct += int(answer_match)
        source_text = truth.get("Data Sources", truth.get("evidences", ""))
        evidence_match = None
        if source_text:
            evidence_total += 1
            try:
                expected_sources = json.loads(source_text)
                actual_sources = json.loads(predicted["evidences"])
                evidence_match = expected_sources == actual_sources
                evidence_exact += int(evidence_match)
            except json.JSONDecodeError:
                evidence_match = False
        details.append(
            {"id": row_id, "answer_type": answer_type, "answer_match": answer_match, "evidence_match": evidence_match}
        )
    return {
        "exact_match": {"correct": exact_correct, "total": exact_total, "score": exact_correct / exact_total if exact_total else None},
        "evidence_exact": {
            "correct": evidence_exact,
            "total": evidence_total,
            "score": evidence_exact / evidence_total if evidence_total else None,
        },
        "llm_judge_rows": sum(
            truth.get("Answer Type", truth.get("answer_type", "")).casefold() == "llm_judge"
            for truth in truth_rows
        ),
        "details": details,
    }

