from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..model_client import ModelClient
from ..models import Evidence
from ..text import compact_answer, normalize_text, tokens


def solve_from_context(question: str, evidences: list[Evidence], workdir: Path, config: dict[str, Any]) -> str | None:
    context = build_context(question, evidences, workdir, int(config.get("retrieval", {}).get("max_context_chars", 12000)))
    if not context:
        return None
    client = ModelClient(config, "text")
    reply = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Answer from the provided data-lake context only. "
                    "The question may include a Question contract; obey its language, source, modality, and format constraints exactly. "
                    "Use known intermediate answers when they are supported by the context. "
                    "If the context is insufficient, answer exactly: Not enough data to answer. "
                    "Return only the answer."
                ),
            },
            {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context}"},
        ]
    )
    return compact_answer(reply) if reply else None


def build_context(question: str, evidences: list[Evidence], workdir: Path, limit: int) -> str:
    chunks = []
    used = 0
    query_terms = set(tokens(question))
    for ev in evidences:
        record = ev.record
        text = ev.content
        if not text and record.extracted_text_path:
            path = workdir / record.extracted_text_path
            if path.exists():
                text = path.read_text(encoding="utf-8", errors="ignore")
        elif not text and record.metadata:
            text = json.dumps(record.metadata, ensure_ascii=False, default=str)
        if not text:
            continue
        remaining = limit - used
        if remaining <= 0:
            break
        norm = normalize_text(text)
        positions = [norm.find(term) for term in query_terms if len(term) > 2 and norm.find(term) >= 0]
        if positions:
            pos = min(positions)
            start = max(0, pos - 2000)
            snippet = text[start : start + remaining]
        else:
            snippet = text[:remaining]
        kind = ev.metadata.get("kind", "file") if ev.metadata else "file"
        piece = f"\nSOURCE: {record.path} [{kind}]\n{snippet}"
        chunks.append(piece)
        used += len(piece)
    return "\n".join(chunks)
