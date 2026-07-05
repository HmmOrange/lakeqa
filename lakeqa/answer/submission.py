from __future__ import annotations

import csv
import glob
import json
import os
import re
import tempfile
from pathlib import Path, PurePosixPath

from ..contracts import AnswerRecord, QuestionRecord
from ..questions import infer_answer_contract, read_questions


HEADER = ["id", "answer", "evidences"]
INVALID_ANSWERS = {"", "nan", "none", "null"}
ERROR_MARKERS = (
    "traceback (most recent call last)",
    "internal error",
    "unresolved_error",
    "exception:",
    "error:",
)


class SubmissionValidationError(ValueError):
    pass


def _validate_evidence_path(value: str, lake_root: Path) -> None:
    if not value or "\\" in value:
        raise SubmissionValidationError(f"Evidence must be a non-empty forward-slash path: {value!r}")
    if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise SubmissionValidationError(f"Absolute evidence path is forbidden: {value!r}")
    posix = PurePosixPath(value)
    if ".." in posix.parts or "." in posix.parts:
        raise SubmissionValidationError(f"Evidence traversal is forbidden: {value!r}")

    root = lake_root.resolve()
    pattern = str(root.joinpath(*posix.parts))
    has_glob = any(char in value for char in "*?[")
    matches = [Path(item).resolve() for item in glob.glob(pattern)] if has_glob else [Path(pattern).resolve()]
    existing = [item for item in matches if item.is_file()]
    if not existing:
        raise SubmissionValidationError(f"Evidence does not resolve to an in-lake file: {value!r}")
    for item in existing:
        try:
            item.relative_to(root)
        except ValueError as exc:
            raise SubmissionValidationError(f"Evidence escapes lake root: {value!r}") from exc


def _read_submission_raw(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise SubmissionValidationError("Submission must be UTF-8 without BOM")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SubmissionValidationError("Submission is not valid UTF-8") from exc
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        rows = list(reader)
    return header, rows


def validate_submission(
    questions_path: Path,
    submission_path: Path,
    lake_root: Path,
) -> list[AnswerRecord]:
    questions = read_questions(questions_path)
    header, rows = _read_submission_raw(submission_path)
    if header != HEADER:
        raise SubmissionValidationError(f"Header must be exactly {HEADER}, got {header}")
    if len(rows) != len(questions):
        raise SubmissionValidationError(
            f"Row count mismatch: expected {len(questions)}, got {len(rows)}"
        )

    expected_ids = [question.id for question in questions]
    actual_ids = [row["id"] for row in rows]
    if actual_ids != expected_ids:
        missing = [item for item in expected_ids if item not in actual_ids]
        extra = [item for item in actual_ids if item not in expected_ids]
        raise SubmissionValidationError(
            f"IDs/order mismatch; missing={missing}, extra={extra}, actual={actual_ids}"
        )

    answers: list[AnswerRecord] = []
    for question, row in zip(questions, rows, strict=True):
        answer = row["answer"]
        if answer.strip().casefold() in INVALID_ANSWERS:
            raise SubmissionValidationError(f"Invalid empty/null answer for ID {question.id!r}")
        folded = answer.casefold()
        if any(marker in folded for marker in ERROR_MARKERS):
            raise SubmissionValidationError(f"Internal error leaked into answer for ID {question.id!r}")
        contract = infer_answer_contract(question.question)
        if ("\n" in answer or "\r" in answer) and not contract.multiline_allowed:
            raise SubmissionValidationError(f"Multiline answer is not allowed for ID {question.id!r}")

        evidence_text = row["evidences"]
        try:
            evidences = json.loads(evidence_text)
        except json.JSONDecodeError as exc:
            raise SubmissionValidationError(
                f"Evidence for ID {question.id!r} is not valid JSON"
            ) from exc
        if not isinstance(evidences, list) or not all(isinstance(item, str) for item in evidences):
            raise SubmissionValidationError(
                f"Evidence for ID {question.id!r} must be a JSON array of strings"
            )
        if len(evidences) != len(set(evidences)):
            raise SubmissionValidationError(f"Duplicate evidence for ID {question.id!r}")
        for evidence in evidences:
            _validate_evidence_path(evidence, lake_root)
        answers.append(AnswerRecord(question.id, answer, evidences))
    return answers


def write_submission_atomic(
    questions_path: Path,
    output_path: Path,
    lake_root: Path,
    answers: list[AnswerRecord],
) -> None:
    questions = read_questions(questions_path)
    if [item.id for item in answers] != [item.id for item in questions]:
        raise SubmissionValidationError("Answers do not match question IDs and order")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(HEADER)
            for item in answers:
                writer.writerow(
                    [
                        item.id,
                        item.answer,
                        json.dumps(item.evidences, ensure_ascii=False, separators=(",", ":")),
                    ]
                )
        validated = validate_submission(questions_path, temporary, lake_root)
        if [(item.id, item.answer, item.evidences) for item in validated] != [
            (item.id, item.answer, item.evidences) for item in answers
        ]:
            raise SubmissionValidationError("CSV round-trip changed submission content")
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
