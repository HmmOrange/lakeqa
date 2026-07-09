from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ...model_client import ModelClient, image_part
from ...models import Evidence, FileRecord
from ...text import normalize_text
from ..common import (
    filter_by_kind,
    has_item_collection_language,
    scoped_records,
    text_for_record,
    user_question,
    wants_count,
    wants_list,
)


def solve_observation_query(
    question: str,
    evidences: list[Evidence],
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    original = user_question(question)
    norm = normalize_text(original)
    if not has_item_collection_language(original):
        return None
    if not (wants_count(original) or wants_list(original)):
        return None
    if not any(term in norm for term in ("contain", "contains", "show", "shows", "have", "has", "with", "exactly")):
        return None
    if any(term in norm for term in ("extension", ".png", ".jpg", ".jpeg", ".pdf", ".csv", ".xlsx")):
        return None

    records = filter_by_kind(original, scoped_records(original, evidences, workdir))
    limit = int(config.get("solvers", {}).get("max_observation_items", 40))
    records = records[:limit]
    if not records:
        return None

    matches: list[FileRecord] = []
    for record in records:
        verdict = _item_matches(original, record, workdir, config)
        if verdict is None:
            return None
        if verdict:
            matches.append(record)

    if wants_count(original):
        return str(len(matches))
    if wants_list(original):
        return ", ".join(record.path for record in matches)
    return None


def _item_matches(question: str, record: FileRecord, workdir: Path, config: dict[str, Any]) -> bool | None:
    if record.modality == "image":
        ocr = text_for_record(record, workdir).strip()
        text_verdict = _text_observation_match(question, ocr)
        if text_verdict is not None:
            return text_verdict
        client = ModelClient(config, "vision")
        if not client.available:
            return None
        prompt = (
            "Evaluate whether this single data-lake item satisfies the condition in the question. "
            "Use the image and OCR text if provided. Return JSON only as {\"matches\": true} or {\"matches\": false}. "
            "Do not answer the aggregate question and do not use other files.\n\n"
            f"Question: {question}\nFile: {record.path}\nOCR text:\n{ocr[:2000]}"
        )
        reply = client.chat(
            [{"role": "user", "content": [{"type": "text", "text": prompt}, image_part(record.abs_path)]}],
            timeout=int(config.get("solvers", {}).get("observation_timeout_seconds", 60)),
        )
        return _parse_match(reply)

    text = text_for_record(record, workdir)
    if not text.strip():
        return None
    client = ModelClient(config, "text")
    if not client.available:
        return None
    reply = client.chat(
        [
            {
                "role": "system",
                "content": "Return JSON only as {\"matches\": true} or {\"matches\": false}.",
            },
            {
                "role": "user",
                "content": (
                    "Evaluate whether this single data-lake item satisfies the condition in the question. "
                    "Do not answer the aggregate question and do not use other files.\n\n"
                    f"Question: {question}\nFile: {record.path}\nContent:\n{text[:6000]}"
                ),
            },
        ],
        timeout=int(config.get("solvers", {}).get("observation_timeout_seconds", 60)),
    )
    return _parse_match(reply)


def _parse_match(reply: str | None) -> bool | None:
    if not reply:
        return None
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    value = payload.get("matches")
    return value if isinstance(value, bool) else None


def _text_observation_match(question: str, text: str) -> bool | None:
    norm = normalize_text(question)
    if "digit" not in norm or not any(term in norm for term in ("exactly one", "single", "one digit")):
        return None
    digits = _visible_digits(text)
    if not digits:
        return None
    return len(digits) == 1


def _visible_digits(text: str) -> list[str]:
    clean = text.split("\n[[", 1)[0].casefold()
    clean = re.sub(r"<div\b[^>]*data-label=[\"']page-footer[\"'][^>]*>.*?</div>", " ", clean, flags=re.DOTALL)
    clean = re.sub(r"\sdata-bbox=[\"'][^\"']*[\"']", " ", clean)
    clean = re.sub(r"https?://[^\s<]+|www\.[^\s<]+", " ", clean)
    clean = re.sub(r"\bresolution\s+\d+\s*x\s*\d+\s*px\b", " ", clean)
    clean = re.sub(r"\b\d+\s*x\s*\d+\b", " ", clean)
    clean = re.sub(r"\b(?:x|x2|y|y2|angle|bbox|id)\s*[:=]\s*\d+\b", " ", clean)
    digits: list[str] = []
    for value in re.findall(r"(?<![a-z0-9])\d+(?![a-z0-9])", clean):
        if len(value) == 1:
            digits.append(value)
        elif value == "0123456789":
            digits.extend(value)
    for value in re.findall(r"\bnumber\s+['\"]?(\d)['\"]?", clean):
        digits.append(value)
    return list(dict.fromkeys(digits))
