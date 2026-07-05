from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..contracts import AnswerRecord, RunConfig
from ..indexing.catalog import Catalog


PIPELINE_VERSION = "2026-07-05.4"


def run_signature(questions_path: Path, config: RunConfig, catalog: Catalog) -> str:
    digest = hashlib.sha256(questions_path.read_bytes())
    digest.update(PIPELINE_VERSION.encode("ascii"))
    digest.update(
        json.dumps(
            {
                "text": config.text_model,
                "text_base_url": config.text_base_url,
                "vision": config.vision_model,
                "vision_base_url": config.vision_base_url,
                "embedding": config.embedding_model,
                "embedding_base_url": config.embedding_base_url,
                "audio": config.audio_model,
                "audio_base_url": config.audio_base_url,
                "local_audio_model": config.local_audio_model,
                "temperature": config.temperature,
                "max_output_tokens": config.max_output_tokens,
                "enable_thinking": config.enable_thinking,
            },
            sort_keys=True,
        ).encode()
    )
    for item in catalog.list_files():
        digest.update(item["path"].encode("utf-8"))
        digest.update(item["content_hash"].encode("ascii"))
        digest.update(item["parser_version"].encode("ascii"))
        digest.update(item["config_fingerprint"].encode("ascii"))
    return digest.hexdigest()[:20]


class CheckpointStore:
    def __init__(self, workdir: Path, signature: str):
        run_dir = workdir / "runs" / signature
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "answers.jsonl"
        self.report_path = run_dir / "report.json"

    def load(self) -> dict[str, AnswerRecord]:
        result: dict[str, AnswerRecord] = {}
        if not self.path.exists():
            return result
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            result[item["id"]] = AnswerRecord(
                item["id"], item["answer"], item["evidences"], item.get("trace", {})
            )
        return result

    def append(self, answer: AnswerRecord) -> None:
        payload = json.dumps(
            {
                "id": answer.id,
                "answer": answer.answer,
                "evidences": answer.evidences,
                "trace": answer.trace,
            },
            ensure_ascii=False,
            default=str,
        )
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def write_report(self, report: dict[str, Any]) -> None:
        temporary = self.report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, self.report_path)
