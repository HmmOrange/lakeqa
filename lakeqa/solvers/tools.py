from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..models import Evidence
from .audio import solve_audio
from .categories import EvidenceCategories, categorize_evidences
from .documents import solve_from_context
from .media import solve_images
from .tables import solve_sql, solve_table


ToolFn = Callable[[str, list[Evidence], EvidenceCategories, Path, dict[str, Any]], str | None]


@dataclass(frozen=True)
class SolverTool:
    name: str
    available: Callable[[EvidenceCategories], bool]
    run: ToolFn


def solver_tools() -> list[SolverTool]:
    return [
        SolverTool("sql_query", lambda cat: bool(cat.sql), _run_sql),
        SolverTool("table_query", lambda cat: bool(cat.tables), _run_table),
        SolverTool("image_inspection", lambda cat: bool(cat.images), _run_images),
        SolverTool("audio_transcription", lambda cat: bool(cat.audio), _run_audio),
        SolverTool("context_rag", lambda cat: bool(cat.all), _run_context),
    ]


def solve_with_tools(question: str, evidences: list[Evidence], workdir: Path, config: dict[str, Any]) -> str | None:
    categories = categorize_evidences(evidences)
    for tool in solver_tools():
        if not tool.available(categories):
            continue
        answer = tool.run(question, evidences, categories, workdir, config)
        if answer and answer.strip() and answer.strip() != "Not enough data to answer.":
            return answer
    return None


def _run_sql(
    question: str,
    _evidences: list[Evidence],
    categories: EvidenceCategories,
    _workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_sql(question, categories.sql, config)


def _run_table(
    question: str,
    _evidences: list[Evidence],
    categories: EvidenceCategories,
    _workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_table(question, categories.tables, config)


def _run_images(
    question: str,
    _evidences: list[Evidence],
    categories: EvidenceCategories,
    _workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_images(question, categories.images, config)


def _run_audio(
    question: str,
    _evidences: list[Evidence],
    categories: EvidenceCategories,
    _workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_audio(question, categories.audio, config)


def _run_context(
    question: str,
    evidences: list[Evidence],
    _categories: EvidenceCategories,
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_from_context(question, evidences, workdir, config)
