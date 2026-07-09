from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..models import Evidence
from ..query_tools.content import solve_content_query
from ..query_tools.inventory import solve_inventory_query
from ..query_tools.observations import solve_observation_query
from ..query_tools.router import plan_query
from ..query_tools.structure import solve_structure_query
from ..text import is_abstention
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
        SolverTool("inventory_query", lambda _cat: True, _run_inventory),
        SolverTool("content_query", lambda _cat: True, _run_content),
        SolverTool("structure_query", lambda _cat: True, _run_structure),
        SolverTool("observation_query", lambda _cat: True, _run_observations),
        SolverTool("sql_query", lambda cat: bool(cat.sql), _run_sql),
        SolverTool("table_query", lambda cat: bool(cat.tables), _run_table),
        SolverTool("image_inspection", lambda cat: bool(cat.images), _run_images),
        SolverTool("audio_transcription", lambda cat: bool(cat.audio), _run_audio),
        SolverTool("context_rag", lambda cat: bool(cat.all), _run_context),
    ]


def solve_with_tools(question: str, evidences: list[Evidence], workdir: Path, config: dict[str, Any]) -> str | None:
    file_evidences = _expand_to_original_files(evidences, workdir)
    categories = categorize_evidences(file_evidences)
    tools_by_name = {tool.name: tool for tool in solver_tools()}
    plan = plan_query(question)
    primary_names = [name for name in plan.primary_tool_names if name in tools_by_name]
    fallback_names = [name for name in plan.tool_names if name in tools_by_name and name not in primary_names]
    skip_extra = set()
    if not _expensive_structured_fallback_enabled(config):
        skip_extra = {"sql_query", "table_query"}
        fallback_names = [name for name in fallback_names if name not in skip_extra]
    extra_names = [
        name
        for name in tools_by_name
        if name not in set(primary_names) and name not in set(fallback_names) and name not in skip_extra
    ]
    for tool_name in (*primary_names, *fallback_names, *extra_names):
        tool = tools_by_name[tool_name]
        if not tool.available(categories):
            continue
        answer = tool.run(question, file_evidences, categories, workdir, config)
        if not is_abstention(answer):
            return answer
    return None


def _expensive_structured_fallback_enabled(config: dict[str, Any]) -> bool:
    settings = config.get("solvers", {}) if isinstance(config.get("solvers"), dict) else {}
    return bool(settings.get("expensive_structured_fallback"))


def _expand_to_original_files(evidences: list[Evidence], workdir: Path) -> list[Evidence]:
    grouped: dict[str, list[Evidence]] = {}
    for evidence in evidences:
        grouped.setdefault(evidence.record.path, []).append(evidence)

    expanded: list[Evidence] = []
    for matches in grouped.values():
        best = max(matches, key=lambda item: item.score)
        record = best.record
        content = ""
        extracted_exists = bool(
            record.extracted_text_path and (workdir / record.extracted_text_path).exists()
        )
        if not extracted_exists and record.metadata:
            content = json.dumps(record.metadata, ensure_ascii=False, default=str)
        if not extracted_exists and not content:
            content = "\n\n".join(
                dict.fromkeys(item.content.strip() for item in matches if item.content.strip())
            )
        reasons = tuple(dict.fromkeys(reason for item in matches for reason in item.reasons))
        expanded.append(
            Evidence(
                record,
                best.score,
                reasons,
                None,
                content,
                {"kind": "file", "modality": record.modality},
            )
        )
    return expanded


def _run_inventory(
    question: str,
    evidences: list[Evidence],
    _categories: EvidenceCategories,
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_inventory_query(question, evidences, workdir, config)


def _run_content(
    question: str,
    evidences: list[Evidence],
    _categories: EvidenceCategories,
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_content_query(question, evidences, workdir, config)


def _run_structure(
    question: str,
    evidences: list[Evidence],
    _categories: EvidenceCategories,
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_structure_query(question, evidences, workdir, config)


def _run_observations(
    question: str,
    evidences: list[Evidence],
    _categories: EvidenceCategories,
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_observation_query(question, evidences, workdir, config)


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
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    return solve_images(question, categories.images, workdir, config)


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
