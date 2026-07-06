from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path, PurePosixPath

from .models import Answer
from .questions import read_questions


HEADER = ["id", "answer", "evidences"]


def validate_submission(questions_path: Path, submission_path: Path, lake_root: Path) -> list[Answer]:
    questions = read_questions(questions_path)
    with submission_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            raise ValueError(f"Header must be {HEADER}")
        rows = list(reader)
    if [r["id"] for r in rows] != [q.id for q in questions]:
        raise ValueError("Submission IDs/order do not match questions")
    out: list[Answer] = []
    root = lake_root.resolve()
    for row in rows:
        answer = row["answer"].strip()
        if not answer:
            raise ValueError(f"Empty answer for {row['id']}")
        evidences = json.loads(row["evidences"])
        if not isinstance(evidences, list) or not all(isinstance(x, str) for x in evidences):
            raise ValueError(f"Bad evidence list for {row['id']}")
        for evidence in evidences:
            posix = PurePosixPath(evidence)
            if evidence.startswith("/") or ".." in posix.parts:
                raise ValueError(f"Unsafe evidence path: {evidence}")
            if not (root.joinpath(*posix.parts)).is_file():
                raise ValueError(f"Missing evidence: {evidence}")
        out.append(Answer(row["id"], answer, evidences))
    return out


def write_submission(questions_path: Path, output_path: Path, lake_root: Path, answers: list[Answer]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(HEADER)
            for answer in answers:
                writer.writerow([answer.id, answer.answer, json.dumps(answer.evidences, ensure_ascii=False, separators=(",", ":"))])
        validate_submission(questions_path, tmp, lake_root)
        os.replace(tmp, output_path)
    finally:
        tmp.unlink(missing_ok=True)
