from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import duckdb
import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq

from ..contracts import RunConfig
from .text import decode_bytes
from .types import ExtractionResult, IndexUnit


def _artifact_stem(relative_path: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(relative_path).stem).strip("_") or "table"
    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:12]
    return f"{name}-{digest}"


def _sql_literal(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def extract_csv(
    path: Path,
    relative_path: str,
    artifact_dir: Path,
    config: RunConfig,
) -> ExtractionResult:
    text, encoding = decode_bytes(path.read_bytes())
    sample = text[:65536]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    rows = iter(reader)
    header = next(rows, [])
    units: list[IndexUnit] = [
        IndexUnit("table:schema", "table_schema", " | ".join(header), {"columns": header})
    ]
    block: list[list[str]] = []
    row_count = 0
    for row in rows:
        row_count += 1
        block.append(row)
        if len(block) >= config.csv_rows_per_chunk:
            start = row_count - len(block) + 2
            units.append(
                IndexUnit(
                    f"rows:{start}-{row_count + 1}",
                    "table_rows",
                    json.dumps(block, ensure_ascii=False),
                    {"start_row": start, "end_row": row_count + 1},
                )
            )
            block = []
    if block:
        start = row_count - len(block) + 2
        units.append(
            IndexUnit(
                f"rows:{start}-{row_count + 1}",
                "table_rows",
                json.dumps(block, ensure_ascii=False),
                {"start_row": start, "end_row": row_count + 1},
            )
        )

    parquet_dir = artifact_dir / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / f"{_artifact_stem(relative_path)}.parquet"
    parquet_error = ""
    try:
        connection = duckdb.connect()
        source = _sql_literal(path)
        target = _sql_literal(parquet_path)
        connection.execute(
            f"COPY (SELECT * FROM read_csv_auto('{source}', header=true, ignore_errors=true)) "
            f"TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        connection.close()
    except Exception as exc:  # DuckDB reports dialect/type failures per file.
        parquet_error = f"{type(exc).__name__}: {exc}"
        parquet_path.unlink(missing_ok=True)

    return ExtractionResult(
        metadata={
            "encoding": encoding,
            "delimiter": getattr(dialect, "delimiter", ","),
            "columns": header,
            "rows": row_count,
            "parquet": str(parquet_path) if parquet_path.exists() else "",
            "parquet_error": parquet_error,
        },
        units=units,
    )


def _safe_arrow_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool, bytes, date, datetime, time)):
        return value
    return str(value)


def _header_candidates(rows: list[list[Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for index, row in enumerate(rows[:20], start=1):
        nonempty = [value for value in row if value not in (None, "")]
        if not nonempty:
            continue
        strings = sum(isinstance(value, str) for value in nonempty)
        uniqueness = len({str(value).strip().casefold() for value in nonempty}) / len(nonempty)
        score = strings / len(nonempty) * 0.7 + uniqueness * 0.3
        candidates.append({"row": index, "score": round(score, 4), "values": [str(v) for v in nonempty[:50]]})
    return sorted(candidates, key=lambda item: item["score"], reverse=True)[:5]


def _sampled_row_numbers(max_row: int, preview_rows: int, limit: int = 24) -> set[int]:
    remaining = max_row - preview_rows
    if remaining <= 0:
        return set()
    if remaining <= limit:
        return set(range(preview_rows + 1, max_row + 1))
    return {
        round(preview_rows + 1 + index * (remaining - 1) / (limit - 1))
        for index in range(limit)
    }


def _normal_headers(row: list[Any]) -> list[str] | None:
    values = [str(value).strip() if value not in (None, "") else "" for value in row]
    nonempty = [value for value in values if value]
    if not nonempty or len(nonempty) < max(1, len(values) // 3):
        return None
    result: list[str] = []
    seen: dict[str, int] = {}
    for index, value in enumerate(values, start=1):
        base = value or f"column_{index}"
        seen[base] = seen.get(base, 0) + 1
        result.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return result


def _write_small_sheet_parquet(
    worksheet: Any,
    header_row: int,
    target: Path,
) -> tuple[str, int]:
    all_rows = [[_safe_arrow_value(cell.value) for cell in row] for row in worksheet.iter_rows()]
    if not all_rows or header_row > len(all_rows):
        return "", 0
    headers = _normal_headers(all_rows[header_row - 1])
    if headers is None:
        return "", 0
    records = []
    for row in all_rows[header_row:]:
        padded = row + [None] * (len(headers) - len(row))
        if any(value not in (None, "") for value in padded[: len(headers)]):
            records.append(dict(zip(headers, padded[: len(headers)], strict=True)))
    if not records:
        return "", 0
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        table = pa.Table.from_pylist(records)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        records = [{key: None if value is None else str(value) for key, value in row.items()} for row in records]
        table = pa.Table.from_pylist(records)
    pq.write_table(table, target, compression="zstd")
    return str(target), len(records)


def extract_xlsx(
    path: Path,
    relative_path: str,
    artifact_dir: Path,
    config: RunConfig,
) -> ExtractionResult:
    formula_book = openpyxl.load_workbook(path, read_only=True, data_only=False)
    value_book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    units: list[IndexUnit] = []
    sheet_metadata: list[dict[str, Any]] = []
    normal_book = None
    try:
        small_workbook = sum(ws.max_row * ws.max_column for ws in formula_book.worksheets) <= config.parquet_max_cells
        if small_workbook:
            normal_book = openpyxl.load_workbook(path, read_only=False, data_only=False)

        for sheet_index, (formula_ws, value_ws) in enumerate(
            zip(formula_book.worksheets, value_book.worksheets, strict=True), start=1
        ):
            preview_formula: list[list[Any]] = []
            preview_display: list[list[Any]] = []
            formulas: list[dict[str, Any]] = []
            styles: list[dict[str, Any]] = []
            max_preview = min(formula_ws.max_row, config.workbook_preview_rows)
            formula_rows = formula_ws.iter_rows(min_row=1, max_row=max_preview)
            value_rows = value_ws.iter_rows(min_row=1, max_row=max_preview)
            for row_number, (formula_row, value_row) in enumerate(
                zip(formula_rows, value_rows, strict=True), start=1
            ):
                formula_values: list[Any] = []
                display_values: list[Any] = []
                searchable: list[str] = []
                for formula_cell, value_cell in zip(formula_row, value_row, strict=True):
                    formula_value = formula_cell.value
                    displayed_value = value_cell.value
                    formula_values.append(formula_value)
                    display_values.append(displayed_value)
                    chosen = displayed_value if displayed_value is not None else formula_value
                    if chosen not in (None, ""):
                        searchable.append(f"{formula_cell.coordinate}={chosen}")
                    if isinstance(formula_value, str) and formula_value.startswith("=") and len(formulas) < 500:
                        formulas.append(
                            {
                                "cell": formula_cell.coordinate,
                                "formula": formula_value,
                                "displayed": displayed_value,
                            }
                        )
                    if getattr(formula_cell, "has_style", False) and len(styles) < 500:
                        styles.append(
                            {
                                "cell": formula_cell.coordinate,
                                "style_id": getattr(formula_cell, "style_id", getattr(formula_cell, "_style_id", 0)),
                                "number_format": formula_cell.number_format,
                            }
                        )
                preview_formula.append(formula_values)
                preview_display.append(display_values)
                if searchable:
                    units.append(
                        IndexUnit(
                            f"sheet:{formula_ws.title}:row:{row_number}",
                            "workbook_row",
                            " | ".join(searchable),
                            {"sheet": formula_ws.title, "row": row_number},
                        )
                    )

            sampled_rows = _sampled_row_numbers(formula_ws.max_row, max_preview)
            if sampled_rows:
                formula_rows = formula_ws.iter_rows(min_row=max_preview + 1, max_row=formula_ws.max_row)
                value_rows = value_ws.iter_rows(min_row=max_preview + 1, max_row=formula_ws.max_row)
                for row_number, (formula_row, value_row) in enumerate(
                    zip(formula_rows, value_rows, strict=True), start=max_preview + 1
                ):
                    if row_number not in sampled_rows:
                        continue
                    searchable = []
                    for formula_cell, value_cell in zip(formula_row, value_row, strict=True):
                        chosen = value_cell.value if value_cell.value is not None else formula_cell.value
                        if chosen not in (None, ""):
                            searchable.append(f"{formula_cell.coordinate}={chosen}")
                    if searchable:
                        units.append(
                            IndexUnit(
                                f"sheet:{formula_ws.title}:sample-row:{row_number}",
                                "workbook_sample_row",
                                " | ".join(searchable),
                                {"sheet": formula_ws.title, "row": row_number},
                            )
                        )

            candidates = _header_candidates(preview_display)
            metadata: dict[str, Any] = {
                "index": sheet_index,
                "name": formula_ws.title,
                "state": formula_ws.sheet_state,
                "max_row": formula_ws.max_row,
                "max_column": formula_ws.max_column,
                "header_candidates": candidates,
                "formula_samples": formulas,
                "style_samples": styles,
                "preview_truncated": formula_ws.max_row > max_preview,
                "sampled_rows": sorted(sampled_rows),
                "merged_ranges": [],
                "hidden_rows": [],
                "hidden_columns": [],
                "comments": [],
                "parquet": "",
            }
            if normal_book is not None:
                normal_ws = normal_book[formula_ws.title]
                metadata["merged_ranges"] = [str(item) for item in normal_ws.merged_cells.ranges]
                metadata["hidden_rows"] = [index for index, dim in normal_ws.row_dimensions.items() if dim.hidden]
                metadata["hidden_columns"] = [key for key, dim in normal_ws.column_dimensions.items() if dim.hidden]
                metadata["comments"] = [
                    {"cell": cell.coordinate, "text": cell.comment.text[:2000]}
                    for row in normal_ws.iter_rows()
                    for cell in row
                    if cell.comment is not None
                ][:500]

            header_row = candidates[0]["row"] if candidates and candidates[0]["score"] >= 0.65 else 1
            cell_count = formula_ws.max_row * formula_ws.max_column
            if cell_count <= config.parquet_max_cells:
                target = artifact_dir / "parquet" / _artifact_stem(relative_path) / f"sheet-{sheet_index}.parquet"
                parquet, parquet_rows = _write_small_sheet_parquet(value_ws, header_row, target)
                metadata["parquet"] = parquet
                metadata["parquet_rows"] = parquet_rows

            summary = (
                f"Workbook sheet {formula_ws.title}; state={formula_ws.sheet_state}; "
                f"rows={formula_ws.max_row}; columns={formula_ws.max_column}; "
                f"headers={json.dumps(candidates[:2], ensure_ascii=False)}"
            )
            units.insert(0, IndexUnit(f"sheet:{formula_ws.title}", "workbook_sheet", summary, metadata))
            sheet_metadata.append(metadata)

        defined_names = []
        try:
            defined_names = [str(item) for item in formula_book.defined_names.values()]
        except Exception:
            defined_names = []
        return ExtractionResult(
            metadata={
                "sheets": sheet_metadata,
                "sheet_count": len(sheet_metadata),
                "defined_names": defined_names,
                "source_preserved": True,
            },
            units=units,
        )
    finally:
        formula_book.close()
        value_book.close()
        if normal_book is not None:
            normal_book.close()


def inspect_workbook_region(
    path: Path,
    sheet_name: str,
    min_row: int,
    max_row: int,
    min_col: int = 1,
    max_col: int | None = None,
) -> list[dict[str, Any]]:
    """Read formula and displayed values together for an on-demand bounded region."""
    if min_row < 1 or max_row < min_row or max_row - min_row > 5000:
        raise ValueError("Workbook inspection must be a bounded positive row range")
    formula_book = openpyxl.load_workbook(path, read_only=True, data_only=False)
    value_book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        formula_ws = formula_book[sheet_name]
        value_ws = value_book[sheet_name]
        final_col = min(max_col or formula_ws.max_column, formula_ws.max_column)
        output = []
        formula_rows = formula_ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=final_col)
        value_rows = value_ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=final_col)
        for f_row, v_row in zip(formula_rows, value_rows, strict=True):
            for formula_cell, value_cell in zip(f_row, v_row, strict=True):
                if formula_cell.value is not None or value_cell.value is not None:
                    output.append(
                        {
                            "cell": formula_cell.coordinate,
                            "formula": formula_cell.value if formula_cell.data_type == "f" else None,
                            "raw": formula_cell.value,
                            "displayed": value_cell.value,
                            "number_format": formula_cell.number_format,
                            "style_id": getattr(formula_cell, "style_id", getattr(formula_cell, "_style_id", 0)),
                        }
                    )
        return output
    finally:
        formula_book.close()
        value_book.close()
