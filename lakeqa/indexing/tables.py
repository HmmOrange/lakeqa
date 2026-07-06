from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import openpyxl


def csv_preview(path: Path, delimiter: str = ",", limit: int = 25) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(65536)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel_tab if delimiter == "\t" else csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        rows = []
        for index, row in enumerate(reader):
            if index >= limit:
                break
            rows.append(dict(row))
    return {"columns": reader.fieldnames or [], "preview": rows}


def workbook_preview(path: Path, limit: int) -> dict[str, Any]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = []
    for ws in wb.worksheets:
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= limit:
                break
            rows.append([cell for cell in row])
        sheets.append({"name": ws.title, "max_row": ws.max_row, "max_column": ws.max_column, "preview": rows})
    wb.close()
    return {"sheets": sheets}


def table_text(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, ensure_ascii=False, default=str)
