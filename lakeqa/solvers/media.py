from __future__ import annotations

from pathlib import Path
from typing import Any

from ..model_client import ModelClient, image_part
from ..models import FileRecord
from ..text import compact_answer


def solve_images(question: str, images: list[FileRecord], workdir: Path, config: dict[str, Any]) -> str | None:
    if not images:
        return None
    vision = ModelClient(config, "vision")
    if not vision.available:
        return None
    observations: list[str] = []
    for record in images[: int(config.get("solvers", {}).get("max_images", 12))]:
        if record.extracted_text_path:
            ocr_path = workdir / record.extracted_text_path
            if ocr_path.exists():
                ocr_text = ocr_path.read_text(encoding="utf-8", errors="ignore").strip()
                if ocr_text:
                    observations.append(f"SOURCE: {record.path}\nOCR TEXT:\n{ocr_text[:2500]}")
        prompt = (
            "Inspect this image for the question. Transcribe any visible text exactly enough to use as evidence, "
            "then describe the relevant visual facts. Do not answer from outside the image.\n\n"
            f"Question: {question}\nFile: {record.path}"
        )
        reply = vision.chat(
            [{"role": "user", "content": [{"type": "text", "text": prompt}, image_part(record.abs_path)]}],
            timeout=60,
        )
        if reply:
            observations.append(f"SOURCE: {record.path}\n{reply}")
    if not observations:
        return None
    text = ModelClient(config, "text")
    if not text.available:
        return compact_answer("\n".join(observations))
    reply = text.chat(
        [
            {
                "role": "system",
                "content": (
                    "Answer the question using only the image observations. Return only the answer. "
                    "If the observations are insufficient, answer exactly: Not enough data to answer."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nImage observations:\n" + "\n\n".join(observations),
            },
        ],
        timeout=90,
    )
    return compact_answer(reply) if reply else None
