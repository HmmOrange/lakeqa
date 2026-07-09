from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from ..models import FileRecord
from ..progress import ProgressBar
from .audio import transcribe_audio
from .documents import LEGACY_OFFICE_EXT, MARKITDOWN_EXT, extract_document_text
from .embeddings import write_embeddings
from .modalities import detect_modality
from .ocr import extract_image_text
from .summaries import summarize_markdown
from .units import EvidenceUnit, unit_from_payload, unit_payload, units_for_record


def _safe_name(rel: str) -> str:
    return hashlib.sha1(rel.encode("utf-8")).hexdigest() + ".txt"


def _index_file(
    path: Path,
    lake: Path,
    workdir: Path,
    text_dir: Path,
    unit_parts_dir: Path,
    config: dict[str, Any],
    report: Callable[[str], None] | None = None,
) -> tuple[FileRecord, int, Path]:
    rel = path.relative_to(lake).as_posix()
    notify = report or (lambda _status: None)
    modality = detect_modality(path)
    metadata: dict[str, Any] = {}
    text_path: str | None = None
    text = ""
    try:
        notify(f"extracting: {rel}")
        if modality in {"document", "table"}:
            text = extract_document_text(path)
            if path.suffix.lower() in MARKITDOWN_EXT:
                converter = "office-to-markitdown" if path.suffix.lower() in LEGACY_OFFICE_EXT else "markitdown"
                metadata = {"converter": converter, "suffix": path.suffix.lower()}
        elif modality == "audio":
            text, error = transcribe_audio(path, config)
            metadata = {"suffix": path.suffix.lower(), "transcribed": bool(text.strip())}
            if error:
                metadata["transcription_error"] = error
        elif modality == "image":
            text, error = extract_image_text(path, config)
            metadata = {"suffix": path.suffix.lower(), "ocr": bool(text.strip())}
            if error:
                metadata["ocr_error"] = error
        else:
            metadata = {"suffix": path.suffix.lower()}
    except Exception as exc:
        metadata["index_error"] = str(exc)
    if text.strip():
        out = text_dir / _safe_name(rel)
        out.write_text(text, encoding="utf-8", errors="replace")
        text_path = out.relative_to(workdir).as_posix()
    record = FileRecord(rel, path, modality, path.suffix.lower(), path.stat().st_size, text_path, metadata)
    notify(f"summarizing: {rel}")
    summary = summarize_markdown(path, text, config) if text.strip() else None
    max_chunks = max(0, int(config.get("indexing", {}).get("max_chunks_per_file", 300)))
    notify(f"sampling chunks: {rel}")
    units = units_for_record(record, text, summary, max_chunks=max_chunks)
    part_path = unit_parts_dir / (_safe_name(rel) + ".jsonl")
    with part_path.open("w", encoding="utf-8") as handle:
        for unit in units:
            handle.write(json.dumps(unit_payload(unit), ensure_ascii=False, default=str) + "\n")
    return record, len(units), part_path


def _iter_units(path: Path) -> Iterator[EvidenceUnit]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            yield unit_from_payload(json.loads(line))


def build_index(lake: Path, workdir: Path, config: dict[str, Any]) -> dict[str, Any]:
    lake = lake.resolve()
    index_dir = workdir / "index"
    text_dir = index_dir / "text"
    unit_parts_dir = index_dir / "unit_parts"
    index_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    unit_parts_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(item for item in lake.rglob("*") if item.is_file())
    settings = config.get("indexing", {})
    concurrency = max(1, int(settings.get("concurrency", config.get("concurrency", 5))))
    progress = ProgressBar("Indexing files", len(files))
    results: dict[Path, tuple[FileRecord, int, Path]] = {}
    try:
        if concurrency == 1:
            for path in files:
                results[path] = _index_file(
                    path,
                    lake,
                    workdir,
                    text_dir,
                    unit_parts_dir,
                    config,
                    progress.set_status,
                )
                progress.set_status(f"completed: {path.relative_to(lake).as_posix()}")
                progress.update()
        else:
            regular_files = [path for path in files if path.suffix.lower() not in LEGACY_OFFICE_EXT]
            legacy_files = [path for path in files if path.suffix.lower() in LEGACY_OFFICE_EXT]
            stage_events: Queue[str] = Queue()
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures: dict[Future[tuple[FileRecord, int, Path]], Path] = {
                    executor.submit(
                        _index_file,
                        path,
                        lake,
                        workdir,
                        text_dir,
                        unit_parts_dir,
                        config,
                        stage_events.put,
                    ): path
                    for path in regular_files
                }
                for path in legacy_files:
                    results[path] = _index_file(
                        path,
                        lake,
                        workdir,
                        text_dir,
                        unit_parts_dir,
                        config,
                        progress.set_status,
                    )
                    progress.set_status(f"completed: {path.relative_to(lake).as_posix()}")
                    progress.update()
                pending = set(futures)
                while pending:
                    try:
                        while True:
                            progress.set_status(stage_events.get_nowait())
                    except Empty:
                        pass
                    done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    for future in done:
                        path = futures[future]
                        results[path] = future.result()
                        progress.set_status(f"completed: {path.relative_to(lake).as_posix()}")
                        progress.update()
    finally:
        progress.close()

    records = [results[path][0] for path in files]
    unit_count = sum(results[path][1] for path in files)

    with (index_dir / "catalog.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record_payload(record), ensure_ascii=False, default=str) + "\n")
    units_path = index_dir / "units.jsonl"
    with units_path.open("w", encoding="utf-8") as handle:
        for path in files:
            with results[path][2].open("r", encoding="utf-8") as part:
                for line in part:
                    handle.write(line)
    embedding_count = write_embeddings(_iter_units(units_path), index_dir, config, total_units=unit_count)
    return {
        "files": len(records),
        "units": unit_count,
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
