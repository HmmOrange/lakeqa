from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..contracts import RunConfig
from .extractors import extract_file, modality_for
from .types import ExtractionResult, IndexUnit


PARSER_VERSION = "2026-07-05.4"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUMMARY_UNIT_LIMIT = 16
SUMMARY_EXCERPT_CHARS = 160
SUMMARY_MAX_CHARS = 3600


@dataclass
class IngestReport:
    discovered: int = 0
    indexed: int = 0
    unchanged: int = 0
    removed: int = 0
    errors: int = 0
    statuses: dict[str, int] = field(default_factory=dict)
    capabilities: dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "discovered": self.discovered,
            "indexed": self.indexed,
            "unchanged": self.unchanged,
            "removed": self.removed,
            "errors": self.errors,
            "statuses": self.statuses,
            "capabilities": self.capabilities,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _config_fingerprint(config: RunConfig) -> str:
    raw = json.dumps(
        {
            "csv_rows_per_chunk": config.csv_rows_per_chunk,
            "workbook_preview_rows": config.workbook_preview_rows,
            "parquet_max_cells": config.parquet_max_cells,
            "local_ocr": config.local_ocr,
            "vision_ocr": config.vision_ocr,
            "vision_model": config.vision_model if config.vision_ocr else "",
            "vision_base_url": config.vision_base_url if config.vision_ocr else "",
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _group_key(relative_path: str) -> str:
    path = Path(relative_path)
    stem = path.stem
    suffix = path.suffix.casefold()
    page_match = re.match(r"^(.*(?:page[-_]?))\d+$", stem, re.IGNORECASE)
    if page_match:
        value = f"{page_match.group(1)}*{path.suffix}"
        return (path.parent / value).as_posix() if path.parent.as_posix() != "." else value
    if suffix in IMAGE_SUFFIXES and path.parent.as_posix() != ".":
        return f"{path.parent.as_posix()}/*"
    numbered = re.match(r"^(.*?)[-_]?\d+$", stem)
    if numbered and len(numbered.group(1)) >= 4:
        value = f"{numbered.group(1)}*"
        return (path.parent / value).as_posix() if path.parent.as_posix() != "." else value
    return ""


def _evenly_spaced_indices(length: int, limit: int) -> list[int]:
    if length <= limit:
        return list(range(length))
    return sorted({round(index * (length - 1) / (limit - 1)) for index in range(limit)})


def _representative_excerpt(value: str, max_chars: int) -> str:
    compact = re.sub(r"\s+", " ", value).strip()
    if len(compact) <= max_chars:
        return compact
    width = max_chars // 3
    middle = max(0, (len(compact) - width) // 2)
    return " … ".join((compact[:width], compact[middle : middle + width], compact[-width:]))


def _file_relations(
    relative_path: str, result: ExtractionResult, known_paths: set[str]
) -> list[str]:
    """Find explicit and structural relationships without interpreting file content."""
    source = Path(relative_path)
    relations: list[str] = []

    for target in result.metadata.get("links", []):
        clean = str(target).split("#", 1)[0].split("?", 1)[0]
        resolved = (source.parent / clean).as_posix()
        if resolved in known_paths and resolved != relative_path:
            relations.append(resolved)

    searchable = "\n".join(unit.content for unit in result.units).casefold()
    for candidate in known_paths:
        if candidate == relative_path:
            continue
        name = Path(candidate).name.casefold()
        if len(name) >= 5 and (name in searchable or candidate.casefold() in searchable):
            relations.append(candidate)

    group = _group_key(relative_path)
    if group:
        relations.extend(
            candidate for candidate in known_paths
            if candidate != relative_path and _group_key(candidate) == group
        )
    return list(dict.fromkeys(relations))


def _add_retrieval_summary(
    relative_path: str, modality: str, result: ExtractionResult, known_paths: set[str]
) -> None:
    content_units = [unit for unit in result.units if unit.content.strip()]
    sampled = [content_units[index] for index in _evenly_spaced_indices(len(content_units), SUMMARY_UNIT_LIMIT)]
    relations = _file_relations(relative_path, result, known_paths)
    result.metadata["related_files"] = relations
    lines = [
        f"File {relative_path}; modality={modality}; status={result.status}; "
        f"content_units={len(content_units)}. Representative content from across the file:"
    ]
    if relations:
        lines.append("Related files for cross-file synthesis: " + ", ".join(relations))
    lines.extend(
        f"[{unit.locator} | {unit.kind}] {_representative_excerpt(unit.content, SUMMARY_EXCERPT_CHARS)}"
        for unit in sampled
    )
    # Keep the complete digest inside the embedding document's 4,000-character
    # allowance, including its PATH and TYPE prefix.
    summary = "\n".join(lines)[:SUMMARY_MAX_CHARS]
    result.metadata["retrieval_summary"] = summary
    result.units.insert(
        0,
        IndexUnit(
            "file:summary",
            "retrieval_summary",
            summary,
            {"sampled_units": len(sampled), "total_units": len(content_units)},
        ),
    )


class Catalog:
    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir = self.workdir / "artifacts"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.workdir / "catalog.sqlite3"
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "Catalog":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                extension TEXT NOT NULL,
                mime TEXT NOT NULL,
                modality TEXT NOT NULL,
                group_key TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                parser_version TEXT NOT NULL,
                config_fingerprint TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS units (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                locator TEXT NOT NULL,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                FOREIGN KEY(path) REFERENCES files(path) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_units_path ON units(path);
            CREATE INDEX IF NOT EXISTS idx_files_group ON files(group_key);
            CREATE TABLE IF NOT EXISTS file_embeddings (
                path TEXT NOT NULL,
                model TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                PRIMARY KEY(path, model)
            );
            """
        )
        try:
            self.connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS units_fts USING fts5(path UNINDEXED, locator UNINDEXED, kind UNINDEXED, content, tokenize='unicode61')"
            )
            self.fts_available = True
        except sqlite3.OperationalError:
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS units_fts(path TEXT, locator TEXT, kind TEXT, content TEXT)"
            )
            self.fts_available = False
        self.connection.commit()

    def ingest(self, lake_root: Path, config: RunConfig) -> IngestReport:
        root = lake_root.resolve()
        if not root.is_dir():
            raise ValueError(f"Lake root is not a directory: {lake_root}")
        report = IngestReport(
            capabilities={
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "ffprobe": shutil.which("ffprobe") is not None,
                "libreoffice": shutil.which("soffice") is not None,
                "tesseract": shutil.which("tesseract") is not None,
                "vision_ocr": bool(
                    config.vision_ocr and config.vision_model and config.vision_base_url
                ),
            }
        )
        fingerprint = _config_fingerprint(config)
        files = sorted((path for path in root.rglob("*") if path.is_file()), key=lambda item: item.as_posix())
        known_paths = {path.relative_to(root).as_posix() for path in files}
        report.discovered = len(files)
        current_paths: set[str] = set()
        for path in files:
            relative = path.relative_to(root).as_posix()
            current_paths.add(relative)
            stat = path.stat()
            digest = _sha256(path)
            previous = self.connection.execute(
                "SELECT content_hash, parser_version, config_fingerprint FROM files WHERE path = ?", (relative,)
            ).fetchone()
            if (
                previous
                and previous["content_hash"] == digest
                and previous["parser_version"] == PARSER_VERSION
                and previous["config_fingerprint"] == fingerprint
            ):
                report.unchanged += 1
                continue

            try:
                result = extract_file(path, relative, self.artifact_dir, config)
            except Exception as exc:
                result = ExtractionResult(status="error", error=f"{type(exc).__name__}: {exc}")
            _add_retrieval_summary(relative, modality_for(path), result, known_paths)
            self._replace_file(relative, path, stat, digest, fingerprint, result)
            report.indexed += 1
            report.statuses[result.status] = report.statuses.get(result.status, 0) + 1
            if result.status == "error":
                report.errors += 1

        known = {row["path"] for row in self.connection.execute("SELECT path FROM files")}
        for removed in known - current_paths:
            self._delete_path(removed)
            report.removed += 1
        self.connection.commit()
        return report

    def _delete_path(self, relative: str) -> None:
        self.connection.execute("DELETE FROM file_embeddings WHERE path = ?", (relative,))
        self.connection.execute("DELETE FROM units_fts WHERE path = ?", (relative,))
        self.connection.execute("DELETE FROM units WHERE path = ?", (relative,))
        self.connection.execute("DELETE FROM files WHERE path = ?", (relative,))

    def _replace_file(
        self,
        relative: str,
        path: Path,
        stat: Any,
        digest: str,
        fingerprint: str,
        result: Any,
    ) -> None:
        self._delete_path(relative)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.connection.execute(
            """
            INSERT INTO files(
                path, content_hash, size, mtime_ns, extension, mime, modality,
                group_key, status, error, metadata_json, parser_version,
                config_fingerprint, indexed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                relative,
                digest,
                stat.st_size,
                stat.st_mtime_ns,
                path.suffix.casefold(),
                mime,
                modality_for(path),
                _group_key(relative),
                result.status,
                result.error,
                json.dumps(result.metadata, ensure_ascii=False, default=str),
                PARSER_VERSION,
                fingerprint,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        for unit in result.units:
            metadata = json.dumps(unit.metadata, ensure_ascii=False, default=str)
            self.connection.execute(
                "INSERT INTO units(path, locator, kind, content, metadata_json) VALUES (?, ?, ?, ?, ?)",
                (relative, unit.locator, unit.kind, unit.content, metadata),
            )
            self.connection.execute(
                "INSERT INTO units_fts(path, locator, kind, content) VALUES (?, ?, ?, ?)",
                (relative, unit.locator, unit.kind, unit.content),
            )
        self.connection.commit()

    def file_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM files").fetchone()[0])

    def list_files(self) -> list[dict[str, Any]]:
        return [self._decode_file(row) for row in self.connection.execute("SELECT * FROM files ORDER BY path")]

    def get_file(self, relative_path: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM files WHERE path = ?", (relative_path,)).fetchone()
        return self._decode_file(row) if row else None

    def get_units(self, relative_path: str, limit: int = 1000) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT path, locator, kind, content, metadata_json FROM units WHERE path = ? ORDER BY id LIMIT ?",
            (relative_path, limit),
        )
        return [
            {
                "path": row["path"],
                "locator": row["locator"],
                "kind": row["kind"],
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"]),
            }
            for row in rows
        ]

    def files_in_group(self, group_key: str) -> list[str]:
        return [
            row["path"]
            for row in self.connection.execute(
                "SELECT path FROM files WHERE group_key = ? ORDER BY path", (group_key,)
            )
        ]

    def groups(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for row in self.connection.execute(
            "SELECT group_key, path FROM files WHERE group_key <> '' ORDER BY group_key, path"
        ):
            result.setdefault(row["group_key"], []).append(row["path"])
        return result

    def search_units(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        tokens = [token for token in re.findall(r"[^\W_]+", query.casefold(), re.UNICODE) if len(token) >= 2]
        if not tokens:
            return []
        if self.fts_available:
            expression = " OR ".join(f'"{token.replace(chr(34), chr(34) * 2)}"' for token in tokens[:30])
            try:
                rows = self.connection.execute(
                    "SELECT path, locator, kind, content, bm25(units_fts) AS rank FROM units_fts WHERE units_fts MATCH ? ORDER BY rank LIMIT ?",
                    (expression, limit),
                )
                return [dict(row) for row in rows]
            except sqlite3.OperationalError:
                pass
        clauses = " OR ".join("content LIKE ?" for _ in tokens[:10])
        params: list[Any] = [f"%{token}%" for token in tokens[:10]] + [limit]
        rows = self.connection.execute(
            f"SELECT path, locator, kind, content, 0.0 AS rank FROM units_fts WHERE {clauses} LIMIT ?", params
        )
        return [dict(row) for row in rows]

    def embedding_documents(self, model: str) -> list[dict[str, str]]:
        documents: list[dict[str, str]] = []
        for item in self.list_files():
            existing = self.connection.execute(
                "SELECT content_hash FROM file_embeddings WHERE path = ? AND model = ?",
                (item["path"], model),
            ).fetchone()
            if existing and existing["content_hash"] == item["content_hash"]:
                continue
            units = self.get_units(item["path"], limit=8)
            # The configured Qwen embedding service has a 4096-token context.
            # Keep metadata documents conservative because dense tables tokenize
            # much less efficiently than ordinary prose.
            text = "\n".join(unit["content"] for unit in units)[:4000]
            documents.append(
                {
                    "path": item["path"],
                    "content_hash": item["content_hash"],
                    "text": f"PATH: {item['path']}\nTYPE: {item['modality']}\n{text}",
                }
            )
        return documents

    def save_embeddings(
        self, model: str, records: list[dict[str, str]], vectors: list[list[float]]
    ) -> None:
        if len(records) != len(vectors):
            raise ValueError("Embedding record/vector count mismatch")
        self.connection.executemany(
            "INSERT OR REPLACE INTO file_embeddings(path, model, content_hash, vector_json) VALUES (?, ?, ?, ?)",
            [
                (record["path"], model, record["content_hash"], json.dumps(vector))
                for record, vector in zip(records, vectors, strict=True)
            ],
        )
        self.connection.commit()

    def vector_search(self, model: str, query_vector: list[float], limit: int) -> list[tuple[str, float]]:
        import math

        query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
        results: list[tuple[str, float]] = []
        for row in self.connection.execute(
            "SELECT path, vector_json FROM file_embeddings WHERE model = ?", (model,)
        ):
            vector = json.loads(row["vector_json"])
            if len(vector) != len(query_vector):
                continue
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            score = sum(a * b for a, b in zip(query_vector, vector, strict=True)) / (query_norm * norm)
            results.append((row["path"], score))
        return sorted(results, key=lambda item: (-item[1], item[0]))[:limit]

    @staticmethod
    def _decode_file(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result
