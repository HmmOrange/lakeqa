from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup
from charset_normalizer import from_bytes

from .types import ExtractionResult, IndexUnit


MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "ðŸ", "Ä‘", "Æ°", "á»", "áº")


def _badness(value: str) -> int:
    return value.count("\ufffd") * 20 + sum(value.count(marker) for marker in MOJIBAKE_MARKERS)


def repair_mojibake(value: str) -> str:
    """Repair common UTF-8-as-Latin-1 damage only when the text score improves."""
    best = unicodedata.normalize("NFC", value)
    while True:
        candidates = [best]
        for encoding in ("latin-1", "cp1252"):
            try:
                repaired = best.encode(encoding).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            candidates.append(unicodedata.normalize("NFC", repaired))
        improved = min(candidates, key=lambda item: (_badness(item), -len(item)))
        if _badness(improved) >= _badness(best):
            return best
        best = improved


def decode_bytes(raw: bytes) -> tuple[str, str]:
    match = from_bytes(raw).best()
    if match is None:
        text = raw.decode("utf-8", errors="replace")
        encoding = "utf-8-replace"
    else:
        text = str(match)
        encoding = match.encoding or "unknown"
    return repair_mojibake(text), encoding


def chunk_text(text: str, max_chars: int = 6000) -> list[str]:
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        if current and size + len(paragraph) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        if len(paragraph) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current, size = [], 0
            chunks.extend(paragraph[index : index + max_chars] for index in range(0, len(paragraph), max_chars))
        else:
            current.append(paragraph)
            size += len(paragraph) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks or ([text] if text else [])


def extract_plain_text(path: Path) -> ExtractionResult:
    text, encoding = decode_bytes(path.read_bytes())
    units = [IndexUnit(f"chunk:{index}", "text", chunk) for index, chunk in enumerate(chunk_text(text))]
    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text) if path.suffix.casefold() == ".md" else []
    return ExtractionResult(
        metadata={"encoding": encoding, "characters": len(text), "links": links}, units=units
    )


def extract_html(path: Path) -> ExtractionResult:
    text, encoding = decode_bytes(path.read_bytes())
    soup = BeautifulSoup(text, "html.parser")
    for node in soup(["script", "style", "noscript"]):
        node.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    links = [link.get("href") for link in soup.find_all("a", href=True)]
    visible = soup.get_text("\n", strip=True)
    units = [IndexUnit("document", "html", chunk) for chunk in chunk_text(visible)]
    return ExtractionResult(
        metadata={"encoding": encoding, "title": title, "links": links[:1000]},
        units=units,
    )
