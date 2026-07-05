from __future__ import annotations

import re
import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader

from .text import chunk_text
from .types import ExtractionResult, IndexUnit


def render_pdf_pages(
    path: Path,
    cache_dir: Path,
    pages: list[int] | None = None,
    max_pages: int = 60,
) -> list[tuple[Path, int]]:
    """Render bounded PDF pages lazily; never called during ingestion."""
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for on-demand PDF rendering") from exc
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    output_dir = cache_dir / "rendered" / digest
    output_dir.mkdir(parents=True, exist_ok=True)
    document = fitz.open(path)
    try:
        selected = pages or list(range(1, min(len(document), max_pages) + 1))
        if len(selected) > max_pages:
            raise ValueError(f"Refusing to render more than {max_pages} pages in one question")
        output = []
        for page_number in selected:
            if page_number < 1 or page_number > len(document):
                continue
            target = output_dir / f"page-{page_number:04d}.png"
            if not target.exists():
                page = document.load_page(page_number - 1)
                page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(target)
            output.append((target, page_number))
        return output
    finally:
        document.close()


def render_office_document(path: Path, cache_dir: Path, max_pages: int = 60) -> list[tuple[Path, int]]:
    """Convert an Office document to PDF in cache, then render its pages lazily."""
    soffice = shutil.which("soffice")
    if soffice is None:
        raise RuntimeError("LibreOffice is required to render Office documents")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    output_dir = cache_dir / "office-render" / digest
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{path.stem}.pdf"
    if not pdf_path.exists():
        completed = subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(output_dir), str(path)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if completed.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"LibreOffice conversion failed: {completed.stderr[-1000:]}")
    return render_pdf_pages(pdf_path, cache_dir, max_pages=max_pages)


def extract_pdf(path: Path) -> ExtractionResult:
    reader = PdfReader(path)
    units: list[IndexUnit] = []
    scanned_pages: list[int] = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < 20:
            scanned_pages.append(index)
        for chunk_index, chunk in enumerate(chunk_text(text)):
            units.append(IndexUnit(f"page:{index}:chunk:{chunk_index}", "pdf_text", chunk, {"page": index}))
    metadata = {
        "pages": len(reader.pages),
        "scanned_page_candidates": scanned_pages,
        "rendered": False,
    }
    return ExtractionResult(metadata=metadata, units=units or [IndexUnit("document", "pdf_metadata", path.name)])


def _xml_text(raw: bytes) -> str:
    root = ElementTree.fromstring(raw)
    values = [node.text for node in root.iter() if node.tag.rsplit("}", 1)[-1] in {"t", "tab", "br"} and node.text]
    return " ".join(values)


def extract_docx(path: Path) -> ExtractionResult:
    units: list[IndexUnit] = []
    linked_media: list[str] = []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if "word/document.xml" in names:
            text = _xml_text(archive.read("word/document.xml"))
            units.extend(IndexUnit(f"chunk:{i}", "docx_text", chunk) for i, chunk in enumerate(chunk_text(text)))
        linked_media = [name for name in names if name.startswith("word/media/")]
        comments = 0
        if "word/comments.xml" in names:
            comments = _xml_text(archive.read("word/comments.xml")).count(" ") + 1
    return ExtractionResult(metadata={"embedded_media": linked_media, "comment_text_tokens": comments}, units=units)


def extract_pptx(path: Path) -> ExtractionResult:
    units: list[IndexUnit] = []
    with zipfile.ZipFile(path) as archive:
        slides = sorted(
            (name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
            key=lambda name: int(re.search(r"(\d+)", name).group(1)),
        )
        for index, name in enumerate(slides, start=1):
            text = _xml_text(archive.read(name))
            units.append(IndexUnit(f"slide:{index}", "slide_text", text, {"slide": index}))
    return ExtractionResult(metadata={"slides": len(units), "rendered": False}, units=units)


def extract_legacy_ppt(path: Path, artifact_dir: Path) -> ExtractionResult:
    soffice = shutil.which("soffice")
    if soffice is None:
        return ExtractionResult(
            status="metadata_only",
            metadata={"converter": "unavailable", "requires": "LibreOffice"},
            units=[IndexUnit("document", "legacy_ppt_metadata", path.name)],
        )
    output_dir = artifact_dir / "office"
    output_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for output_format, extractor in (("pdf", extract_pdf), ("pptx", extract_pptx)):
        converted = output_dir / f"{path.stem}.{output_format}"
        converted.unlink(missing_ok=True)
        completed = subprocess.run(
            [soffice, "--headless", "--convert-to", output_format, "--outdir", str(output_dir), str(path)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if completed.returncode != 0 or not converted.exists():
            errors.append(f"{output_format}: {completed.stderr[-500:]}")
            continue
        try:
            result = extractor(converted)
        except Exception as exc:
            errors.append(f"{output_format}: {type(exc).__name__}: {exc}")
            continue
        result.metadata["converted_from"] = path.name
        result.metadata["converted_artifact"] = str(converted)
        result.metadata["converted_format"] = output_format
        return result
    return ExtractionResult(
        status="error",
        error="; ".join(errors)[-1000:],
        metadata={"converter": "LibreOffice"},
    )
