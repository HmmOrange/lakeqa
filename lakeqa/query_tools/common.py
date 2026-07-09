from __future__ import annotations

import re
from pathlib import Path

from ..indexing.catalog import load_index
from ..models import Evidence, FileRecord
from ..text import normalize_text, tokens


def all_records(workdir: Path) -> list[FileRecord]:
    try:
        return load_index(workdir)
    except RuntimeError:
        return []


def quoted_terms(question: str) -> list[str]:
    question = user_question(question)
    terms = [
        next(item for item in match if item)
        for match in re.findall(r'"([^"]+)"|“([^”]+)”', question)
    ]
    return [term.strip() for term in terms if term.strip()]


def user_question(question: str) -> str:
    return question.split("\n\nQuestion contract:", 1)[0].strip()


def scoped_records(question: str, evidences: list[Evidence], workdir: Path) -> list[FileRecord]:
    records = all_records(workdir)
    terms = [normalize_text(term).replace("\\", "/") for term in quoted_terms(question)]
    for term in terms:
        matches = [record for record in records if term in normalize_text(record.path).replace("\\", "/")]
        if matches:
            return sorted(matches, key=lambda record: record.path)
    if evidences:
        return list({evidence.record.path: evidence.record for evidence in evidences}.values())
    return records


def text_for_record(record: FileRecord, workdir: Path) -> str:
    if record.extracted_text_path:
        path = workdir / record.extracted_text_path
        if path.exists():
            return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def filter_by_kind(question: str, records: list[FileRecord]) -> list[FileRecord]:
    norm = normalize_text(question)
    filtered = records
    if any(term in norm for term in ("image", "images", "ảnh", "hình")):
        filtered = [record for record in filtered if record.modality == "image"]
    elif any(term in norm for term in ("document", "documents", "pdf", "docx", "ppt")):
        filtered = [record for record in filtered if record.modality == "document"]
    elif any(term in norm for term in ("table", "tables", "csv", "xlsx", "spreadsheet")):
        filtered = [record for record in filtered if record.modality == "table"]
    elif "audio" in norm:
        filtered = [record for record in filtered if record.modality == "audio"]

    extensions = extension_filters(question)
    if extensions:
        filtered = [record for record in filtered if record.abs_path.suffix.lower() in extensions]
    return filtered


def extension_filters(question: str) -> set[str]:
    norm = normalize_text(question)
    extensions = {match.casefold() for match in re.findall(r"\.[a-z0-9]{1,8}\b", norm)}
    for token in tokens(norm):
        if token in {"png", "jpg", "jpeg", "pdf", "csv", "xlsx", "docx", "pptx", "txt", "html", "sql"}:
            extensions.add("." + token)
    return extensions


def wants_count(question: str) -> bool:
    norm = normalize_text(question)
    return any(term in norm for term in ("how many", "count", "number of", "bao nhiêu", "so luong", "số lượng"))


def wants_list(question: str) -> bool:
    norm = normalize_text(question)
    return any(term in norm for term in ("which", "what files", "list", "liệt kê", "những"))


def has_item_collection_language(question: str) -> bool:
    norm = normalize_text(question)
    return any(
        term in norm
        for term in (
            "file", "files", "folder", "folders", "extension", "image", "images",
            "document", "documents", "table", "tables", "audio",
        )
    )
