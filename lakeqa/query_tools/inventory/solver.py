from __future__ import annotations

from pathlib import Path
from typing import Any

from ...models import Evidence
from ...text import normalize_text
from ..common import (
    extension_filters,
    filter_by_kind,
    has_item_collection_language,
    scoped_records,
    user_question,
    wants_count,
    wants_list,
)


def solve_inventory_query(
    question: str,
    evidences: list[Evidence],
    workdir: Path,
    _config: dict[str, Any],
) -> str | None:
    original = user_question(question)
    norm = normalize_text(original)
    if not has_item_collection_language(original):
        return None
    if any(term in norm for term in ("character", "characters", "word", "words")):
        return None
    if wants_count(original) and not _counts_inventory_entity(norm):
        return None
    if _needs_content_or_observation(norm) and not extension_filters(original):
        return None

    records = filter_by_kind(original, scoped_records(original, evidences, workdir))
    if not records:
        return None

    if "extension" in norm and not extension_filters(original) and wants_list(original):
        extensions = sorted({record.abs_path.suffix.lower() or "(none)" for record in records})
        return ", ".join(extensions)
    if wants_count(original):
        return str(len(records))
    if wants_list(original):
        return ", ".join(record.path for record in records[:50])
    return None


def _needs_content_or_observation(norm_question: str) -> bool:
    return any(term in norm_question for term in ("contain", "contains", "show", "shows", "have", "has", "with"))


def _counts_inventory_entity(norm_question: str) -> bool:
    count_markers = ("how many", "number of", "count")
    entity_terms = (
        "file", "files", "folder", "folders", "image", "images", "document", "documents",
        "table", "tables", "extension", "extensions",
    )
    for marker in count_markers:
        pos = norm_question.find(marker)
        if pos < 0:
            continue
        window = norm_question[pos : pos + 80]
        if any(term in window for term in entity_terms):
            return True
    return False
