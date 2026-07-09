from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ...models import Evidence
from ...text import normalize_text, tokens
from ..common import filter_by_kind, quoted_terms, scoped_records, text_for_record, user_question, wants_count, wants_list


def solve_content_query(
    question: str,
    evidences: list[Evidence],
    workdir: Path,
    _config: dict[str, Any],
) -> str | None:
    original = user_question(question)
    norm = normalize_text(original)
    if not any(term in norm for term in ("character", "characters", "word", "words", "mention", "contains", "contain")):
        return None
    if any(term in norm for term in ("image", "images", "ảnh", "hình")) and not any(term in norm for term in ("text", "ocr", "mention")):
        return None

    records = filter_by_kind(original, scoped_records(original, evidences, workdir))
    if not records:
        return None

    if any(term in norm for term in ("character", "characters")):
        return str(sum(len(text_for_record(record, workdir)) for record in records))
    if any(term in norm for term in ("word", "words")) and wants_count(original):
        return str(sum(len(tokens(text_for_record(record, workdir))) for record in records))

    phrase = _content_phrase(original)
    if not phrase:
        return None
    phrase_norm = normalize_text(phrase)
    matches = [
        record
        for record in records
        if phrase_norm in normalize_text(text_for_record(record, workdir))
    ]
    if wants_count(original):
        return str(len(matches))
    if wants_list(original):
        return ", ".join(record.path for record in matches[:50])
    return None


def _content_phrase(question: str) -> str | None:
    terms = quoted_terms(question)
    if len(terms) >= 2:
        return terms[-1]
    match = re.search(r"\b(?:contain|contains|mention|mentions)\s+(.+)$", question, flags=re.IGNORECASE)
    if not match:
        return None
    phrase = match.group(1).strip(" ?.!")
    return phrase or None
