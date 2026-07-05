from __future__ import annotations

import csv
import re
from pathlib import Path

from .contracts import AnswerContract, QuestionRecord
from .indexing.text import repair_mojibake


ID_COLUMNS = ("id", "STT")
QUESTION_COLUMNS = ("question", "Question")


def _pick_column(fieldnames: list[str], choices: tuple[str, ...]) -> str:
    for choice in choices:
        if choice in fieldnames:
            return choice
    folded = {name.casefold(): name for name in fieldnames}
    for choice in choices:
        if choice.casefold() in folded:
            return folded[choice.casefold()]
    raise ValueError(f"Missing required column; expected one of {choices}")


def read_questions(path: Path) -> list[QuestionRecord]:
    """Read only IDs and questions; ground-truth columns never leave this boundary."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Question file has no header")
        id_col = _pick_column(reader.fieldnames, ID_COLUMNS)
        question_col = _pick_column(reader.fieldnames, QUESTION_COLUMNS)
        result = []
        seen: set[str] = set()
        for index, row in enumerate(reader):
            raw_id = row.get(id_col)
            question = row.get(question_col)
            if raw_id is None or raw_id == "":
                raise ValueError(f"Missing ID at input row {index + 2}")
            if question is None or not question.strip():
                raise ValueError(f"Missing question for ID {raw_id!r}")
            if raw_id in seen:
                raise ValueError(f"Duplicate question ID {raw_id!r}")
            seen.add(raw_id)
            result.append(QuestionRecord(raw_id, repair_mojibake(question), index))
    return result


def infer_answer_contract(question: str) -> AnswerContract:
    folded = question.casefold()
    rounding = None
    match = re.search(r"(?:round(?:ed)?|làm tròn)[^\d]{0,20}(\d+)", folded)
    if match:
        rounding = int(match.group(1))
    elif any(term in folded for term in ("round", "decimal place", "làm tròn")):
        number_words = {
            "zero": 0,
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
        }
        rounding = next(
            (value for word, value in number_words.items() if re.search(rf"\b{word}\b", folded)),
            None,
        )
    return AnswerContract(
        multiline_allowed=any(term in folded for term in ("multiline", "multi-line", "nhiều dòng")),
        uppercase_only=any(term in folded for term in ("uppercase", "chữ hoa", "capital letters")),
        rounding_digits=rounding,
        multiple_choice=bool(re.search(r"(?:^|\n)\s*[a-d][.)]", question, re.IGNORECASE)),
    )
