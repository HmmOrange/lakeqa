from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import openpyxl
import pyarrow.parquet as pq

from ..indexing.catalog import Catalog
from ..indexing.text import decode_bytes, repair_mojibake


STOPWORDS = {
    "what", "which", "where", "when", "with", "from", "that", "this", "the", "and", "are",
    "how", "many", "file", "data", "column", "columns", "value", "values", "found", "samples",
    "các", "những", "trong", "được", "nào", "của", "bao", "nhiêu", "cho", "với", "một",
}


def query_terms(question: str) -> list[str]:
    fixed = repair_mojibake(question).casefold()
    terms = [
        token
        for token in re.findall(r"[^\W_]+(?:-[^\W_]+)?", fixed, re.UNICODE)
        if len(token) >= 3 and token not in STOPWORDS and not token.isdigit()
    ]
    expanded: list[str] = []
    for term in terms:
        expanded.append(term)
        if "-" in term:
            expanded.extend(part for part in term.split("-") if len(part) >= 3)
        if len(term) >= 10:
            expanded.append(term[:8])
    return list(dict.fromkeys(expanded))[:60]


def _normalized(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold(), flags=re.UNICODE)


def _match_score(values: list[Any], terms: list[str], related_terms: list[str], prefix: str = "") -> int:
    text = _normalized(prefix + " | " + " | ".join(str(value) for value in values if value not in (None, "")))
    question_hits = sum(_normalized(term).strip() in text for term in terms)
    related_hits = sum(_normalized(term).strip() in text for term in related_terms)
    return question_hits * 3 + related_hits


def _project_row(
    headers: list[Any],
    values: list[Any],
    terms: list[str],
    related_terms: list[str],
) -> dict[str, Any]:
    if len(values) <= 30:
        return {
            str(headers[index] if index < len(headers) and headers[index] not in (None, "") else f"column_{index + 1}"): value
            for index, value in enumerate(values)
            if value not in (None, "")
        }
    projected: dict[str, Any] = {}
    for index, value in enumerate(values):
        if value in (None, ""):
            continue
        header = str(
            headers[index] if index < len(headers) and headers[index] not in (None, "") else f"column_{index + 1}"
        )
        field_text = _normalized(f"{header} {value}")
        relevant = index < 3 or any(
            _normalized(term).strip() in field_text for term in terms + related_terms
        )
        if relevant:
            projected[header] = value
    return projected


def search_workbook(
    path: Path,
    terms: list[str],
    related_terms: list[str] | None = None,
    preferred_sheets: list[str] | None = None,
    max_matches: int = 120,
) -> list[dict[str, Any]]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    scored: list[tuple[int, dict[str, Any]]] = []
    related_terms = related_terms or []
    try:
        worksheets = workbook.worksheets
        if preferred_sheets:
            preferred = {name.casefold() for name in preferred_sheets}
            worksheets = [ws for ws in worksheets if ws.title.casefold() in preferred]
        for worksheet in worksheets:
            headers: list[Any] = []
            for row_number, row in enumerate(worksheet.iter_rows(values_only=True), start=1):
                values = list(row)
                if row_number == 1:
                    headers = values
                score = _match_score(values, terms, related_terms, worksheet.title)
                if score:
                    scored.append(
                        (
                            score,
                            {
                                "sheet": worksheet.title,
                                "row": row_number,
                                "score": score,
                                "values": _project_row(headers or values, values, terms, related_terms),
                            },
                        )
                    )
        scored.sort(key=lambda item: (-item[0], item[1]["sheet"], item[1]["row"]))
        return [item for _, item in scored[:max_matches]]
    finally:
        workbook.close()


def search_csv(
    path: Path,
    terms: list[str],
    related_terms: list[str] | None = None,
    max_matches: int = 120,
) -> list[dict[str, Any]]:
    text, _ = decode_bytes(path.read_bytes())
    reader = csv.reader(text.splitlines())
    header = next(reader, [])
    scored: list[tuple[int, dict[str, Any]]] = []
    related_terms = related_terms or []
    for row_number, row in enumerate(reader, start=2):
        score = _match_score(row, terms, related_terms)
        if score:
            scored.append((score, {"row": row_number, "score": score, "values": row[:200]}))
    scored.sort(key=lambda item: (-item[0], item[1]["row"]))
    return [{"row": 1, "values": header}] + [item for _, item in scored[:max_matches]]


def search_parquet(
    path: Path,
    terms: list[str],
    related_terms: list[str] | None = None,
    sheet_name: str = "",
    max_matches: int = 120,
) -> list[dict[str, Any]]:
    related_terms = related_terms or []
    table = pq.read_table(path)
    headers = table.column_names
    scored: list[tuple[int, dict[str, Any]]] = []
    for row_number, record in enumerate(table.to_pylist(), start=2):
        values = [record.get(header) for header in headers]
        score = _match_score(values, terms, related_terms, sheet_name)
        if score:
            scored.append(
                (
                    score,
                    {
                        "sheet": sheet_name,
                        "row": row_number,
                        "score": score,
                        "values": _project_row(headers, values, terms, related_terms),
                    },
                )
            )
    scored.sort(key=lambda item: (-item[0], item[1]["row"]))
    return [item for _, item in scored[:max_matches]]


def _selected_csv_identifiers(paths: list[str], lake_root: Path) -> list[str]:
    identifiers: list[str] = []
    for relative in paths:
        if Path(relative).suffix.casefold() != ".csv":
            continue
        text, _ = decode_bytes((lake_root / Path(relative)).read_bytes())
        for row in csv.reader(text.splitlines()):
            for value in row:
                value = value.strip()
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{2,30}", value):
                    identifiers.append(value.casefold())
                    if len(identifiers) >= 1000:
                        return list(dict.fromkeys(identifiers))
    return list(dict.fromkeys(identifiers))


def enrich_tables(
    question: str,
    selected_paths: list[str],
    lake_root: Path,
    catalog: Catalog,
    max_chars: int = 60000,
) -> tuple[str, dict[str, Any]]:
    terms = query_terms(question)
    if not terms:
        return "", {}
    blocks: list[str] = []
    related_terms = _selected_csv_identifiers(selected_paths, lake_root)
    trace: dict[str, Any] = {
        "terms": terms,
        "related_identifier_count": len(related_terms),
        "matches": {},
    }
    used = 0
    table_paths = [
        path for path in selected_paths if Path(path).suffix.casefold() in {".xlsx", ".csv"}
    ]
    per_file_limit = max(4000, max_chars // max(1, len(table_paths)))
    for relative in selected_paths:
        suffix = Path(relative).suffix.casefold()
        if suffix not in {".xlsx", ".csv"}:
            continue
        source = lake_root / Path(relative)
        record = catalog.get_file(relative) or {}
        if suffix == ".xlsx":
            sheets = record.get("metadata", {}).get("sheets", [])
            scored_sheets = [
                (
                    sum(
                        _normalized(term).strip() in _normalized(sheet.get("name", ""))
                        for term in terms
                    ),
                    sheet,
                )
                for sheet in sheets
            ]
            best_sheet_score = max((score for score, _ in scored_sheets), default=0)
            matching_sheets = [
                sheet
                for score, sheet in scored_sheets
                if score > 0 and score >= max(1, best_sheet_score - 1)
            ]
            if not matching_sheets and len(sheets) == 1:
                matching_sheets = sheets
            parquet_sheets = [sheet for sheet in matching_sheets if sheet.get("parquet")]
            if parquet_sheets and len(parquet_sheets) == len(matching_sheets):
                matches = []
                for sheet in parquet_sheets:
                    matches.extend(
                        search_parquet(
                            Path(sheet["parquet"]),
                            terms,
                            related_terms,
                            sheet_name=sheet.get("name", ""),
                        )
                    )
                matches = sorted(matches, key=lambda item: (-item["score"], item["sheet"], item["row"]))[:120]
            else:
                matches = search_workbook(
                    source,
                    terms,
                    related_terms=related_terms,
                    preferred_sheets=[sheet.get("name", "") for sheet in matching_sheets],
                )
        else:
            matches = search_csv(source, terms, related_terms=related_terms)
        trace["matches"][relative] = len(matches)
        if matches:
            import json

            block = f"TABLE SEARCH: {relative}\n{json.dumps(matches, ensure_ascii=False, default=str)}"
            block = block[:per_file_limit]
            if block:
                blocks.append(block)
                used += len(block)
    return "\n\n".join(blocks), trace
