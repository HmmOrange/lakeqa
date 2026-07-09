from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lakeqa.config import load_config
from lakeqa.model_client import ModelClient
from lakeqa.text import compact_answer, normalize_text, repair_mojibake


SUBMISSION_HEADER = ["id", "answer", "evidences"]
DEFAULT_QUESTIONS = PROJECT_ROOT / "0.Sample_Data - Sample Data.csv"
DEFAULT_SUBMISSION = PROJECT_ROOT / "submission.csv"


@dataclass(frozen=True)
class QuestionRow:
    id: str
    question: str
    groundtruth: str
    answer_type: str
    sources: list[str]


@dataclass(frozen=True)
class SubmissionRow:
    id: str
    answer: str
    evidences: list[str]


def read_questions(path: Path) -> list[QuestionRow]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No questions found in {path}")

    out: list[QuestionRow] = []
    for index, row in enumerate(rows, start=1):
        qid = _first_nonempty(row, "id", "ID", "STT") or str(index)
        question = repair_mojibake(_first_nonempty(row, "question", "Question") or "")
        groundtruth = compact_answer(_first_nonempty(row, "groundtruth", "Groundtruth", "Ground Truth") or "")
        answer_type = (_first_nonempty(row, "answer_type", "Answer Type") or "exact_match").strip().casefold()
        sources = _parse_list(_first_nonempty(row, "data_sources", "Data Sources", "sources", "Sources") or "[]")
        out.append(QuestionRow(qid.strip(), question.strip(), groundtruth.strip(), answer_type, sources))
    return out


def read_submission(path: Path) -> list[SubmissionRow]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != SUBMISSION_HEADER:
            raise ValueError(f"Submission header must be exactly {SUBMISSION_HEADER}")
        rows = list(reader)

    out: list[SubmissionRow] = []
    for row in rows:
        evidences = _parse_list(row["evidences"])
        out.append(SubmissionRow(row["id"].strip(), compact_answer(row["answer"]), evidences))
    return out


def judge(
    questions: list[QuestionRow],
    submission: list[SubmissionRow],
    *,
    llm_client: ModelClient | None,
    timeout: int,
) -> dict[str, Any]:
    if [row.id for row in submission] != [row.id for row in questions]:
        raise ValueError("Submission IDs/order do not match questions")

    rows = []
    answer_scores: list[float] = []
    exact_scores: list[float] = []
    llm_scores: list[float] = []
    unjudged = 0

    for question, prediction in zip(questions, submission, strict=True):
        answer_type = _canonical_answer_type(question.answer_type)
        evidence = _evidence_recall(question.sources, prediction.evidences)
        result: dict[str, Any] = {
            "id": prediction.id,
            "answer_type": answer_type,
            "prediction": prediction.answer,
            "groundtruth": question.groundtruth,
            "answer_score": None,
            "evidence_recall": evidence,
            "evidences": prediction.evidences,
            "expected_sources": question.sources,
        }

        if answer_type == "exact_match":
            score = 1.0 if exact_match(prediction.answer, question.groundtruth) else 0.0
            result["answer_score"] = score
            result["judgment"] = "exact_match"
            exact_scores.append(score)
            answer_scores.append(score)
        elif llm_client and llm_client.available:
            score, reason = llm_judge(llm_client, question, prediction.answer, timeout)
            result["answer_score"] = score
            result["judgment"] = "llm_judge"
            result["reason"] = reason
            llm_scores.append(score)
            answer_scores.append(score)
        else:
            result["judgment"] = "unjudged:no-llm"
            result["reason"] = "LLM judge rows require --llm with an OpenAI-compatible model config."
            unjudged += 1

        rows.append(result)

    return {
        "rows": len(rows),
        "judged_rows": len(answer_scores),
        "unjudged_rows": unjudged,
        "answer_score": _mean(answer_scores),
        "exact_match_score": _mean(exact_scores),
        "llm_judge_score": _mean(llm_scores),
        "evidence_recall": _mean([row["evidence_recall"] for row in rows]),
        "details": rows,
    }


def exact_match(prediction: str, groundtruth: str) -> bool:
    return _normalize_for_exact(prediction) == _normalize_for_exact(groundtruth)


def llm_judge(client: ModelClient, question: QuestionRow, prediction: str, timeout: int) -> tuple[float, str]:
    prompt = (
        "Judge whether the predicted answer is semantically equivalent to the ground truth. "
        "Use the challenge rule for open answers: accept different wording if it answers the same question. "
        "Return only JSON with keys score and reason. score must be 1 for correct or 0 for incorrect.\n\n"
        f"Question: {question.question}\n"
        f"Ground truth: {question.groundtruth}\n"
        f"Predicted answer: {prediction}"
    )
    reply = client.chat(
        [
            {"role": "system", "content": "You are a strict answer judge for a data-lake QA challenge."},
            {"role": "user", "content": prompt},
        ],
        timeout=timeout,
    )
    if not reply:
        return 0.0, "LLM judge returned no response."

    data = _json_from_text(reply)
    if not isinstance(data, dict):
        return 0.0, f"Could not parse judge response: {reply[:300]}"
    try:
        raw_score = float(data.get("score", 0))
    except (TypeError, ValueError):
        raw_score = 0.0
    score = 1.0 if raw_score >= 0.5 else 0.0
    return score, str(data.get("reason", "")).strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Judge an iSE Challenge 2026 submission.csv against a question file with ground truth."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--llm", action="store_true", help="Enable LLM judging for llm_judge answer types.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "lakeqa" / "config.yaml")
    parser.add_argument("--model-role", default="text", help="Model role from config.yaml to use for LLM judging.")
    parser.add_argument("--timeout", type=int, default=90)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config) if args.llm else {}
    client = ModelClient(config, args.model_role) if args.llm else None
    report = judge(
        read_questions(_resolve(args.questions)),
        read_submission(_resolve(args.submission)),
        llm_client=client,
        timeout=args.timeout,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, ensure_ascii=False, indent=2))
    if args.output_json:
        output = _resolve(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _first_nonempty(row: dict[str, str], *keys: str) -> str | None:
    lowered = {key.casefold(): value for key, value in row.items()}
    for key in keys:
        value = lowered.get(key.casefold())
        if value is not None and str(value).strip():
            return str(value)
    return None


def _parse_list(value: str) -> list[str]:
    value = (value or "").strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Expected a JSON list, got {value!r}") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"Expected a JSON list of strings, got {value!r}")
    return parsed


def _canonical_answer_type(value: str) -> str:
    value = value.strip().casefold().replace("-", "_").replace(" ", "_")
    if value in {"llm", "llm_judge", "open", "semantic"}:
        return "llm_judge"
    return "exact_match"


def _normalize_for_exact(value: str) -> str:
    value = normalize_text(compact_answer(value))
    return re.sub(r"\s*([,;:/|])\s*", r"\1", value).strip(" .")


def _evidence_recall(expected: list[str], predicted: list[str]) -> float:
    if not expected:
        return 1.0 if not predicted else 0.0
    hits = 0
    normalized_predictions = [item.replace("\\", "/") for item in predicted]
    for source in expected:
        pattern = source.replace("\\", "/")
        if any(_source_matches(pattern, prediction) for prediction in normalized_predictions):
            hits += 1
    return hits / len(expected)


def _source_matches(pattern: str, prediction: str) -> bool:
    if any(char in pattern for char in "*?[]"):
        return fnmatch.fnmatchcase(prediction, pattern)
    return prediction == pattern


def _json_from_text(value: str) -> Any:
    start = value.find("{")
    end = value.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        return json.loads(value[start : end + 1])
    except json.JSONDecodeError:
        return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
