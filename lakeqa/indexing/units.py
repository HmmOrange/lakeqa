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


def units_for_record(record: FileRecord, text: str, max_chunks: int = 80) -> list[EvidenceUnit]:
    units = [
        EvidenceUnit(
            _unit_id(record.path, "file", 0),
            record.path,
            "file",
            record.path.replace("/", " "),
            {"modality": record.modality, "mime_hint": record.mime_hint, "size": record.size},
        )
    ]
    for index, chunk in enumerate(chunk_text(text)[:max_chunks]):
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
