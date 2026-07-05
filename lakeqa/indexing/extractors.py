from __future__ import annotations

import mimetypes
from pathlib import Path

from ..contracts import RunConfig
from .documents import extract_docx, extract_legacy_ppt, extract_pdf, extract_pptx
from .media import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, extract_audio, extract_image
from .spreadsheets import extract_csv, extract_xlsx
from .text import extract_html, extract_plain_text
from .types import ExtractionResult, IndexUnit


TEXT_EXTENSIONS = {".txt", ".md", ".sql", ".json", ".jsonl", ".xml"}


def modality_for(path: Path) -> str:
    extension = path.suffix.casefold()
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in AUDIO_EXTENSIONS:
        return "audio"
    if extension in {".csv", ".xlsx", ".xls", ".sql", ".parquet"}:
        return "table"
    if extension in {".pdf", ".docx", ".doc", ".ppt", ".pptx", ".html", ".htm"}:
        return "document"
    if extension in TEXT_EXTENSIONS:
        return "text"
    return "unknown"


def extract_file(
    path: Path,
    relative_path: str,
    artifact_dir: Path,
    config: RunConfig,
) -> ExtractionResult:
    extension = path.suffix.casefold()
    if extension == ".csv":
        return extract_csv(path, relative_path, artifact_dir, config)
    if extension == ".xlsx":
        return extract_xlsx(path, relative_path, artifact_dir, config)
    if extension in TEXT_EXTENSIONS:
        return extract_plain_text(path)
    if extension in {".html", ".htm"}:
        return extract_html(path)
    if extension == ".pdf":
        return extract_pdf(path)
    if extension == ".docx":
        return extract_docx(path)
    if extension == ".pptx":
        return extract_pptx(path)
    if extension == ".ppt":
        return extract_legacy_ppt(path, artifact_dir)
    if extension in IMAGE_EXTENSIONS:
        return extract_image(path, config)
    if extension in AUDIO_EXTENSIONS:
        return extract_audio(path)
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return ExtractionResult(
        status="metadata_only",
        metadata={"mime": mime, "extractor": "unavailable"},
        units=[IndexUnit("file", "file_metadata", path.name)],
    )
