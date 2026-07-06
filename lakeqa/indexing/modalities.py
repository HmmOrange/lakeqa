from __future__ import annotations

from pathlib import Path


DOC_EXT = {".pdf", ".docx", ".pptx", ".ppt", ".txt", ".html", ".htm", ".md", ".sql"}
TABLE_EXT = {".csv", ".tsv", ".xlsx", ".xlsm", ".xls"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac"}


def detect_modality(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in TABLE_EXT:
        return "table"
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    return "document"
