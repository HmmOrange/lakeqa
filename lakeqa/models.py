from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FileRecord:
    path: str
    abs_path: Path
    modality: str
    mime_hint: str
    size: int
    extracted_text_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    row_index: int


@dataclass(frozen=True)
class Evidence:
    record: FileRecord
    score: float
    reasons: tuple[str, ...]
    unit_id: str | None = None
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Answer:
    id: str
    answer: str
    evidences: list[str]
