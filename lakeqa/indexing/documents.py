from __future__ import annotations

import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path

import fitz

from ..text import repair_mojibake


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data.strip())


def read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1258", "latin1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="ignore")


def _extract_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        chunks = []
        for name in zf.namelist():
            if name.startswith("word/") and name.endswith(".xml"):
                xml = zf.read(name).decode("utf-8", errors="ignore")
                chunks.extend(re.findall(r"<w:t[^>]*>(.*?)</w:t>", xml))
        return " ".join(re.sub(r"<[^>]+>", " ", item) for item in chunks)


def _extract_pptx(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        chunks = []
        for name in zf.namelist():
            if name.startswith("ppt/slides/") and name.endswith(".xml"):
                xml = zf.read(name).decode("utf-8", errors="ignore")
                chunks.extend(re.findall(r"<a:t>(.*?)</a:t>", xml))
        return " ".join(chunks)


def extract_document_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        with fitz.open(path) as doc:
            return repair_mojibake("\n".join(page.get_text("text") for page in doc))
    if ext == ".docx":
        return repair_mojibake(_extract_docx(path))
    if ext == ".pptx":
        return repair_mojibake(_extract_pptx(path))
    if ext in {".html", ".htm"}:
        parser = _HTMLText()
        parser.feed(read_text_file(path))
        return repair_mojibake("\n".join(parser.parts))
    return repair_mojibake(read_text_file(path))
