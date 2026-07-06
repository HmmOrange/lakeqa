from __future__ import annotations

from pathlib import Path
from typing import Any

from ..models import Evidence
from ..text import compact_answer
from .tools import solve_with_tools


def solve(question: str, evidences: list[Evidence], workdir: Path, config: dict[str, Any]) -> str:
    answer = solve_with_tools(question, evidences, workdir, config)
    if answer:
        return compact_answer(answer)
    return "Not enough data to answer."
