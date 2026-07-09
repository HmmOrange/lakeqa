from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from markitdown import MarkItDown

from ..text import repair_mojibake


MARKITDOWN_EXT = {
    ".csv",
    ".doc",
    ".docx",
    ".htm",
    ".html",
    ".pdf",
    ".ppt",
    ".pptx",
    ".tsv",
    ".xls",
    ".xlsm",
    ".xlsx",
}
LEGACY_OFFICE_EXT = {".doc", ".ppt"}


def read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1258", "latin1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="ignore")


def _markitdown_text(path: Path) -> str:
    return MarkItDown(enable_plugins=False).convert(str(path)).text_content


def _convert_legacy_office(path: Path) -> str:
    if path.suffix.lower() not in LEGACY_OFFICE_EXT:
        raise ValueError(f"Not a legacy Office document: {path}")
    try:
        from win32com.client import DispatchEx
    except ImportError as exc:
        raise RuntimeError("Legacy .doc/.ppt conversion requires pywin32 and Microsoft Office") from exc

    with TemporaryDirectory() as temp_dir:
        if path.suffix.lower() == ".ppt":
            converted = Path(temp_dir) / f"{path.stem}.pptx"
            app = DispatchEx("PowerPoint.Application")
            document = None
            try:
                app.AutomationSecurity = 3
                document = app.Presentations.Open(str(path.resolve()), ReadOnly=True, WithWindow=False)
                document.SaveAs(str(converted), 24)
            finally:
                if document is not None:
                    document.Close()
                app.Quit()
        else:
            converted = Path(temp_dir) / f"{path.stem}.docx"
            app = DispatchEx("Word.Application")
            document = None
            try:
                app.Visible = False
                app.DisplayAlerts = 0
                app.AutomationSecurity = 3
                document = app.Documents.Open(
                    str(path.resolve()), ReadOnly=True, AddToRecentFiles=False, Visible=False
                )
                document.SaveAs2(str(converted), FileFormat=16)
            finally:
                if document is not None:
                    document.Close(False)
                app.Quit()
        return _markitdown_text(converted)


def extract_document_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in LEGACY_OFFICE_EXT:
        return repair_mojibake(_convert_legacy_office(path))
    if ext in MARKITDOWN_EXT:
        return repair_mojibake(_markitdown_text(path))
    return repair_mojibake(read_text_file(path))
