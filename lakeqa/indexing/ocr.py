from __future__ import annotations

from pathlib import Path
from typing import Any

from ..model_client import ModelClient, image_part


def extract_image_text(path: Path, config: dict[str, Any]) -> tuple[str, str | None]:
    client = ModelClient(config, "ocr")
    if not client.available:
        return "", None
    prompt = (
        "Extract all visible text from this image. Preserve line breaks, tables, numbers, "
        "names, and source language. Return only the extracted text. If no text is visible, "
        "return an empty string."
    )
    reply = client.chat(
        [{"role": "user", "content": [{"type": "text", "text": prompt}, image_part(path)]}],
        timeout=int(config.get("indexing", {}).get("ocr_timeout_seconds", 90)),
    )
    if reply is None:
        return "", "ocr request failed"
    text = reply.strip()
    if text.casefold() in {"no text", "no visible text", "empty", "none"}:
        text = ""
    return text, None
