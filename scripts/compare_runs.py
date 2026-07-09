from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Compare two LakeQA answer runs.")
    parser.add_argument("baseline", type=Path, help="Baseline run directory or submission CSV.")
    parser.add_argument("candidate", type=Path, help="Candidate run directory or submission CSV.")
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "0.Sample_Data - Sample Data.csv")
    parser.add_argument("--show-unchanged-failures", action="store_true")
    args = parser.parse_args()

    questions = _read_questions(_resolve(args.questions))
    baseline = _load_run(_resolve(args.baseline))
    candidate = _load_run(_resolve(args.candidate))

    ids = list(dict.fromkeys([*questions.keys(), *baseline["answers"].keys(), *candidate["answers"].keys()]))
    wins: list[str] = []
    losses: list[str] = []
    changed: list[str] = []
    evidence_changed: list[str] = []
    unchanged_failures: list[str] = []

    for qid in ids:
        gt = questions.get(qid, {}).get("groundtruth", "")
        base_answer = baseline["answers"].get(qid, "")
        cand_answer = candidate["answers"].get(qid, "")
        base_ok = _exact(base_answer, gt) if gt else None
        cand_ok = _exact(cand_answer, gt) if gt else None
        if base_answer != cand_answer:
            changed.append(qid)
        if baseline["evidences"].get(qid, []) != candidate["evidences"].get(qid, []):
            evidence_changed.append(qid)
        if base_ok is False and cand_ok is True:
            wins.append(qid)
        elif base_ok is True and cand_ok is False:
            losses.append(qid)
        elif base_ok is False and cand_ok is False:
            unchanged_failures.append(qid)

    print(f"baseline:  {baseline['label']} exact={_score(baseline, questions)}")
    print(f"candidate: {candidate['label']} exact={_score(candidate, questions)}")
    print(f"answer changes: {len(changed)}")
    print(f"evidence changes: {len(evidence_changed)}")
    print(f"wins: {len(wins)} {', '.join(wins) if wins else '-'}")
    print(f"losses: {len(losses)} {', '.join(losses) if losses else '-'}")
    print()

    for heading, qids in [("LOSSES", losses), ("WINS", wins)]:
        print(heading)
        if not qids:
            print("  -")
            continue
        for qid in qids:
            _print_question_delta(qid, questions, baseline, candidate)
        print()

    if args.show_unchanged_failures:
        print("UNCHANGED FAILURES")
        for qid in unchanged_failures:
            _print_question_delta(qid, questions, baseline, candidate)


def _load_run(path: Path) -> dict[str, Any]:
    submission_path = _submission_path(path)
    answers: dict[str, str] = {}
    evidences: dict[str, list[str]] = {}
    with submission_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            qid = (row.get("id") or "").strip()
            if not qid:
                continue
            answers[qid] = (row.get("answer") or "").strip()
            evidences[qid] = _parse_evidences(row.get("evidences") or "")
    return {"label": str(path), "submission": submission_path, "answers": answers, "evidences": evidences}


def _submission_path(path: Path) -> Path:
    if path.is_file():
        return path
    manifest = path / "run_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        candidate = _resolve(Path(str(data.get("submission", ""))))
        if candidate.exists():
            return candidate
    for name in ("submission.csv", "team-2.csv", "team-1.csv"):
        candidate = path / name
        if candidate.exists():
            return candidate
    matches = sorted(path.glob("*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No submission CSV found in {path}")


def _read_questions(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out: dict[str, dict[str, str]] = {}
    for index, row in enumerate(rows, start=1):
        qid = (row.get("id") or row.get("ID") or str(index)).strip()
        out[qid] = {
            "question": _first(row, "Question", "question", "Prompt"),
            "groundtruth": _first(row, "Groundtruth", "groundtruth", "answer"),
        }
    return out


def _first(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value:
            return value.strip()
    return ""


def _parse_evidences(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [item.strip() for item in value.split(";") if item.strip()]
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


def _exact(answer: str, groundtruth: str) -> bool:
    return _norm(answer) == _norm(groundtruth)


def _score(run: dict[str, Any], questions: dict[str, dict[str, str]]) -> str:
    judged = [(qid, data["groundtruth"]) for qid, data in questions.items() if data["groundtruth"]]
    if not judged:
        return "n/a"
    correct = sum(1 for qid, gt in judged if _exact(run["answers"].get(qid, ""), gt))
    return f"{correct}/{len(judged)} ({correct / len(judged):.3f})"


def _norm(value: str) -> str:
    return " ".join(value.casefold().strip().split()).strip(" .")


def _print_question_delta(
    qid: str,
    questions: dict[str, dict[str, str]],
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> None:
    q = questions.get(qid, {})
    print(f"  id={qid}")
    print(f"    q: {q.get('question', '')}")
    print(f"    gt: {q.get('groundtruth', '')}")
    print(f"    baseline:  {baseline['answers'].get(qid, '')}")
    print(f"    candidate: {candidate['answers'].get(qid, '')}")
    print(f"    baseline ev:  {baseline['evidences'].get(qid, [])}")
    print(f"    candidate ev: {candidate['evidences'].get(qid, [])}")


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
