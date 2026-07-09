from __future__ import annotations

from pathlib import Path
from typing import Any

from ..model_client import ModelClient


def _sample_full_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    sections = 6
    width = max(1, limit // sections)
    last_start = max(0, len(text) - width)
    starts = [round(last_start * index / (sections - 1)) for index in range(sections)]
    return "\n\n[... later in file ...]\n\n".join(text[start : start + width] for start in starts)


def summarize_markdown(path: Path, text: str, config: dict[str, Any]) -> str:
    settings = config.get("indexing", {})
    source_chars = int(settings.get("summary_source_chars", 12_000))
    max_chars = int(settings.get("summary_max_chars", 1_800))
    source = _sample_full_text(text, source_chars)
    fallback = f"{path.name}\n{source[:max_chars]}"
    client = ModelClient(config, "text")
    if not client.available:
        return fallback
    reply = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Summarize this Markdown file for semantic retrieval. Include its subject, "
                    "important entities, sections, and table columns. Do not answer questions. "
                    f"Use at most {max_chars} characters."
                ),
            },
            {"role": "user", "content": f"FILE: {path.name}\n\n{source}"},
        ],
        timeout=int(settings.get("summary_timeout_seconds", 90)),
    )
    return reply[:max_chars] if reply else fallback
