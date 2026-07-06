from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}
