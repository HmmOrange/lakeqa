from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class IndexUnit:
    locator: str
    kind: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractionResult:
    status: str = "ok"
    metadata: dict[str, Any] = field(default_factory=dict)
    units: list[IndexUnit] = field(default_factory=list)
    error: str = ""

