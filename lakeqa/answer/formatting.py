from __future__ import annotations

import re

from ..contracts import AnswerContract


def format_answer(value: str, contract: AnswerContract) -> str:
    answer = value.strip()
    if not contract.multiline_allowed:
        answer = re.sub(r"\s*\r?\n\s*", " ", answer)
    if contract.multiple_choice:
        match = re.search(r"\b([A-D])\b", answer, re.IGNORECASE)
        if match:
            answer = match.group(1).upper()
    if contract.rounding_digits is not None and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", answer):
        answer = f"{float(answer):.{contract.rounding_digits}f}"
    if contract.uppercase_only:
        answer = answer.upper()
    return answer

