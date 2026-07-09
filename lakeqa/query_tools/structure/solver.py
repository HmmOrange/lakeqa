from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import openpyxl

from ...models import Evidence, FileRecord
from ...text import normalize_text
from ..common import filter_by_kind, scoped_records, text_for_record, user_question, wants_count


def solve_structure_query(
    question: str,
    evidences: list[Evidence],
    workdir: Path,
    config: dict[str, Any],
) -> str | None:
    original = user_question(question)
    norm = normalize_text(original)
    if not wants_count(original):
        return None
    if not any(term in norm for term in ("row", "rows", "column", "columns", "sheet", "sheets", "page", "pages")):
        return None
    wants_rows = any(term in norm for term in ("row", "rows", "record", "records", "entry", "entries"))
    conservative_counts = _conservative_structure_counts(config)

    records = filter_by_kind(original, scoped_records(original, evidences, workdir))
    if not records:
        return None

    if any(term in norm for term in ("sheet", "sheets")):
        values = [_sheet_count(record) for record in records]
    elif any(term in norm for term in ("column", "columns")) and not (conservative_counts and wants_rows):
        values = [_column_count(record) for record in records]
    elif wants_rows:
        if conservative_counts and len(records) > 1 and not any(term in norm for term in ("total", "all ", "across", "combined")):
            return None
        values = [_row_count(record) for record in records]
    else:
        values = [_page_count(record, workdir) for record in records]

    known = [value for value in values if value is not None]
    if not known:
        return None
    return str(sum(known))


def _conservative_structure_counts(config: dict[str, Any]) -> bool:
    settings = config.get("solvers", {}) if isinstance(config.get("solvers"), dict) else {}
    return bool(settings.get("deterministic_structured"))


def _row_count(record: FileRecord) -> int | None:
    suffix = record.abs_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        rows = _delimited_rows(record.abs_path)
        return max(0, len(rows) - 1) if rows else 0
    if suffix in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        wb = openpyxl.load_workbook(record.abs_path, read_only=True, data_only=True)
        try:
            return sum(_worksheet_data_rows(ws) for ws in wb.worksheets)
        finally:
            wb.close()
    return None


def _column_count(record: FileRecord) -> int | None:
    suffix = record.abs_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        rows = _delimited_rows(record.abs_path)
        return len(rows[0]) if rows else 0
    if suffix in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        wb = openpyxl.load_workbook(record.abs_path, read_only=True, data_only=True)
        try:
            return sum(_worksheet_columns(ws) for ws in wb.worksheets)
        finally:
            wb.close()
    return None


def _sheet_count(record: FileRecord) -> int | None:
    if record.abs_path.suffix.lower() not in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        return None
    wb = openpyxl.load_workbook(record.abs_path, read_only=True, data_only=True)
    try:
        return len(wb.worksheets)
    finally:
        wb.close()


def _page_count(record: FileRecord, workdir: Path) -> int | None:
    text = text_for_record(record, workdir)
    if not text:
        return None
    page_markers = re.findall(r"(?im)^#{1,6}\s*page\s+\d+\b|^[-=]{3,}\s*page\s+\d+\s*[-=]{3,}$", text)
    if page_markers:
        return len(page_markers)
    form_feeds = text.count("\f")
    if form_feeds:
        return form_feeds + 1
    return None


def _delimited_rows(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(65536)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
        return list(csv.reader(handle, dialect=dialect))


def _worksheet_data_rows(ws: openpyxl.worksheet.worksheet.Worksheet) -> int:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return 0
    header = _header_index(rows)
    return sum(1 for row in rows[header + 1 :] if _has_value(row))


def _worksheet_columns(ws: openpyxl.worksheet.worksheet.Worksheet) -> int:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return 0
    return sum(1 for cell in rows[_header_index(rows)] if cell is not None and str(cell).strip())


def _header_index(rows: list[tuple[Any, ...]]) -> int:
    for index, row in enumerate(rows[:20]):
        if _has_value(row):
            return index
    return 0


def _has_value(row: tuple[Any, ...]) -> bool:
    return any(cell is not None and str(cell).strip() for cell in row)
