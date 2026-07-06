from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..models import FileRecord
from ..progress import ProgressBar
from .audio import transcribe_audio
from .documents import extract_document_text
from .embeddings import write_embeddings
from .modalities import detect_modality
from .tables import csv_preview, table_text, workbook_preview
from .units import EvidenceUnit, unit_from_payload, unit_payload, units_for_record


def _safe_name(rel: str) -> str:
    return hashlib.sha1(rel.encode("utf-8")).hexdigest() + ".txt"


def build_index(lake: Path, workdir: Path, config: dict[str, Any]) -> dict[str, Any]:
    lake = lake.resolve()
    index_dir = workdir / "index"
    text_dir = index_dir / "text"
    index_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(item for item in lake.rglob("*") if item.is_file())
    records: list[FileRecord] = []
    units: list[EvidenceUnit] = []
    preview_rows = int(config.get("indexing", {}).get("workbook_preview_rows", 250))
    progress = ProgressBar("Indexing files", len(files))

    for path in files:
        rel = path.relative_to(lake).as_posix()
        modality = detect_modality(path)
        metadata: dict[str, Any] = {}
        text_path: str | None = None
        text = ""
        try:
            if modality == "document":
                text = extract_document_text(path)
            elif modality == "table":
                if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
                    metadata = workbook_preview(path, preview_rows)
                else:
                    metadata = csv_preview(path, "\t" if path.suffix.lower() == ".tsv" else ",")
                text = table_text(metadata)
            elif modality == "audio":
                text, error = transcribe_audio(path, config)
                metadata = {"suffix": path.suffix.lower(), "transcribed": bool(text.strip())}
                if error:
                    metadata["transcription_error"] = error
            else:
                metadata = {"suffix": path.suffix.lower()}
        except Exception as exc:
            metadata["index_error"] = str(exc)
        if text.strip():
            out = text_dir / _safe_name(rel)
            out.write_text(text, encoding="utf-8", errors="replace")
            text_path = out.relative_to(workdir).as_posix()
        record = FileRecord(rel, path, modality, path.suffix.lower(), path.stat().st_size, text_path, metadata)
        records.append(record)
        units.extend(units_for_record(record, text))
        progress.update()
    progress.close()

    with (index_dir / "catalog.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record_payload(record), ensure_ascii=False, default=str) + "\n")
    with (index_dir / "units.jsonl").open("w", encoding="utf-8") as handle:
        for unit in units:
            handle.write(json.dumps(unit_payload(unit), ensure_ascii=False, default=str) + "\n")
    embedding_count = write_embeddings(units, index_dir, config)
    return {
        "files": len(records),
        "units": len(units),
        "embedded_units": embedding_count,
        "workdir": str(workdir),
        "modalities": {m: sum(r.modality == m for r in records) for m in sorted({r.modality for r in records})},
    }


def record_payload(record: FileRecord) -> dict[str, Any]:
    return {
        "path": record.path,
        "abs_path": str(record.abs_path),
        "modality": record.modality,
        "mime_hint": record.mime_hint,
        "size": record.size,
        "extracted_text_path": record.extracted_text_path,
        "metadata": record.metadata,
    }


def load_index(workdir: Path) -> list[FileRecord]:
    path = workdir / "index" / "catalog.jsonl"
    if not path.exists():
        raise RuntimeError(f"Index not found at {path}; run ingest first")
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            records.append(
                FileRecord(
                    item["path"],
                    Path(item["abs_path"]),
                    item["modality"],
                    item["mime_hint"],
                    item["size"],
                    item.get("extracted_text_path"),
                    item.get("metadata") or {},
                )
            )
    return records


def load_units(workdir: Path) -> list[EvidenceUnit]:
    path = workdir / "index" / "units.jsonl"
    if not path.exists():
        return []
    units = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            units.append(unit_from_payload(json.loads(line)))
    return units
