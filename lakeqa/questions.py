from __future__ import annotations

import csv
from pathlib import Path

from .models import Question
from .text import repair_mojibake


def _column(names: list[str], choices: tuple[str, ...]) -> str:
    exact = {name: name for name in names}
    folded = {name.casefold(): name for name in names}
    for choice in choices:
        if choice in exact:
            return exact[choice]
        if choice.casefold() in folded:
            return folded[choice.casefold()]
    raise ValueError(f"Missing column; expected one of {choices}")


def read_questions(path: Path) -> list[Question]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Question CSV has no header")
        id_col = _column(reader.fieldnames, ("id", "STT"))
        q_col = _column(reader.fieldnames, ("question", "Question"))
        out: list[Question] = []
        seen: set[str] = set()
        for index, row in enumerate(reader):
            qid = (row.get(id_col) or "").strip()
            text = repair_mojibake((row.get(q_col) or "").strip())
            if not qid or not text:
                raise ValueError(f"Bad question row {index + 2}")
            if qid in seen:
                raise ValueError(f"Duplicate question ID {qid}")
            seen.add(qid)
            out.append(Question(qid, text, index))
    return out
