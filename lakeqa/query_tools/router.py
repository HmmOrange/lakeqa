from __future__ import annotations

from dataclasses import dataclass

from ..text import normalize_text
from .common import extension_filters, user_question, wants_count, wants_list


@dataclass(frozen=True)
class QueryPlan:
    tool_names: tuple[str, ...]
    primary_tool_names: tuple[str, ...] = ()


GENERAL_TOOL_ORDER = (
    "inventory_query",
    "content_query",
    "structure_query",
    "observation_query",
)

FALLBACK_TOOL_ORDER = (
    "context_rag",
    "sql_query",
    "table_query",
    "image_inspection",
    "audio_transcription",
)


def plan_query(question: str) -> QueryPlan:
    original = user_question(question)
    norm = normalize_text(original)
    ordered: list[str] = []

    if _is_inventory_query(norm, original):
        ordered.append("inventory_query")
    if _is_content_query(norm):
        ordered.append("content_query")
    if _is_structure_query(norm):
        ordered.append("structure_query")
    if _is_observation_query(norm, original):
        ordered.append("observation_query")
    if _is_structured_data_query(norm, original):
        ordered.extend(["sql_query", "table_query"])

    primary = tuple(ordered)
    for name in (*GENERAL_TOOL_ORDER, *FALLBACK_TOOL_ORDER):
        if name not in ordered:
            ordered.append(name)
    return QueryPlan(tuple(ordered), primary)


def _is_inventory_query(norm_question: str, question: str) -> bool:
    if extension_filters(question):
        return True
    if not (wants_count(question) or wants_list(question)):
        return False
    return any(
        term in norm_question
        for term in ("file", "files", "folder", "folders", "extension", "extensions", "image", "images")
    )


def _is_content_query(norm_question: str) -> bool:
    return any(
        term in norm_question
        for term in ("character", "characters", "word", "words", "mention", "mentions", "contains", "contain")
    )


def _is_structure_query(norm_question: str) -> bool:
    return any(term in norm_question for term in ("row", "rows", "column", "columns", "sheet", "sheets", "page", "pages"))


def _is_observation_query(norm_question: str, question: str) -> bool:
    if extension_filters(question):
        return False
    if not (wants_count(question) or wants_list(question)):
        return False
    return any(term in norm_question for term in ("contain", "contains", "show", "shows", "have", "has", "with", "exactly"))


def _is_structured_data_query(norm_question: str, question: str) -> bool:
    extensions = extension_filters(question)
    if extensions & {".csv", ".tsv", ".xlsx", ".xls", ".sql"}:
        return True
    return any(
        term in norm_question
        for term in (
            "average", "mean", "median", "sum", "total", "minimum", "maximum",
            "highest", "lowest", "correlation", "coefficient", "row", "rows",
            "column", "columns", "spreadsheet", "table", "sql",
        )
    )
