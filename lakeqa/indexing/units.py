from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..models import FileRecord


@dataclass(frozen=True)
class EvidenceUnit:
    id: str
    path: str
    kind: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _unit_id(path: str, kind: str, index: int) -> str:
    return hashlib.sha1(f"{path}\0{kind}\0{index}".encode("utf-8")).hexdigest()


def chunk_text(text: str, size: int = 1200, overlap: int = 180) -> list[str]:
    compact = re.sub(r"[ \t]+", " ", text).strip()
    chunks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", compact):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= size:
            chunks.append(paragraph)
            continue
        start = 0
        while start < len(paragraph):
            end = min(start + size, len(paragraph))
            if end < len(paragraph):
                boundary = paragraph.rfind(". ", start, end)
                if boundary > start + size // 2:
                    end = boundary + 1
            chunks.append(paragraph[start:end].strip())
            if end == len(paragraph):
                break
            start = max(start + 1, end - overlap)
    return chunks


def representative_chunks(text: str, max_chunks: int | None, size: int = 1200) -> list[str]:
    if max_chunks is None:
        return chunk_text(text, size=size)
    if max_chunks <= 0 or not text.strip():
        return []

    # Avoid materializing every chunk for very large converted tables. Character-spaced
    # windows retain coverage across the full file with memory bounded by max_chunks.
    if len(text) > max_chunks * size * 2:
        last_start = max(0, len(text) - size)
        starts = [0] if max_chunks == 1 else [round(last_start * i / (max_chunks - 1)) for i in range(max_chunks)]
        return [re.sub(r"\s+", " ", text[start : start + size]).strip() for start in starts]

    chunks = chunk_text(text, size=size)
    if len(chunks) <= max_chunks:
        return chunks
    if max_chunks == 1:
        return [chunks[0]]
    indices = [round((len(chunks) - 1) * i / (max_chunks - 1)) for i in range(max_chunks)]
    return [chunks[index] for index in indices]


def units_for_record(
    record: FileRecord,
    text: str,
    summary: str | None = None,
    max_chunks: int | None = None,
) -> list[EvidenceUnit]:
    units = [
        EvidenceUnit(
            _unit_id(record.path, "file", 0),
            record.path,
            "file",
            record.path.replace("/", " "),
            {"modality": record.modality, "mime_hint": record.mime_hint, "size": record.size},
        )
    ]
    if summary and summary.strip():
        units.append(
            EvidenceUnit(
                _unit_id(record.path, "summary", 0),
                record.path,
                "summary",
                summary.strip(),
                {"modality": record.modality},
            )
        )
    for index, chunk in enumerate(representative_chunks(text, max_chunks)):
        units.append(
            EvidenceUnit(
                _unit_id(record.path, "text", index),
                record.path,
                "text",
                chunk,
                {"modality": record.modality, "chunk": index},
            )
        )
    if record.metadata:
        units.append(
            EvidenceUnit(
                _unit_id(record.path, "metadata", 0),
                record.path,
                "metadata",
                json.dumps(record.metadata, ensure_ascii=False, default=str),
                {"modality": record.modality},
            )
        )
    return units


def unit_payload(unit: EvidenceUnit) -> dict[str, Any]:
    return {
        "id": unit.id,
        "path": unit.path,
        "kind": unit.kind,
        "content": unit.content,
        "metadata": unit.metadata,
    }


def unit_from_payload(item: dict[str, Any]) -> EvidenceUnit:
    return EvidenceUnit(
        item["id"],
        item["path"],
        item["kind"],
        item.get("content", ""),
        item.get("metadata") or {},
    )
