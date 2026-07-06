from __future__ import annotations

import csv
from pathlib import Path

from .text import compact_answer, normalize_text


def evaluate_submission(questions_path: Path, submission_path: Path) -> dict[str, object]:
    with questions_path.open("r", encoding="utf-8-sig", newline="") as handle:
        q_rows = list(csv.DictReader(handle))
    with submission_path.open("r", encoding="utf-8", newline="") as handle:
        s_rows = list(csv.DictReader(handle))
    if not q_rows or "Groundtruth" not in q_rows[0]:
        return {"has_groundtruth": False, "rows": len(s_rows)}
    correct = 0
    judged = []
    for q, s in zip(q_rows, s_rows, strict=False):
        gt = compact_answer(q.get("Groundtruth", ""))
        pred = compact_answer(s.get("answer", ""))
        ok = normalize_text(gt) == normalize_text(pred)
        correct += int(ok)
        judged.append({"id": s.get("id"), "prediction": pred, "groundtruth": gt, "exact": ok})
    return {"has_groundtruth": True, "rows": len(judged), "exact_match": correct / max(len(judged), 1), "judged": judged}
