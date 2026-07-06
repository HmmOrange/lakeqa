from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
import statistics
from pathlib import Path
from typing import Any

import openpyxl

from ..model_client import ModelClient
from ..models import FileRecord
from ..text import compact_answer


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(65536)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel
        return list(csv.DictReader(handle, dialect=dialect))


def table_rows(record: FileRecord) -> list[dict[str, Any]]:
    path = record.abs_path
    if path.suffix.lower() in {".csv", ".tsv"}:
        return read_csv_rows(path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    for ws in wb.worksheets:
        values = list(ws.iter_rows(values_only=True))
        if not values:
            continue
        header_index = 0
        for i, row in enumerate(values[:20]):
            nonempty = [str(c).strip() for c in row if c is not None and str(c).strip()]
            if len(nonempty) >= 2:
                header_index = i
                break
        headers = [str(c).strip() if c is not None else f"col_{i+1}" for i, c in enumerate(values[header_index])]
        for raw in values[header_index + 1 :]:
            if any(c is not None and str(c).strip() for c in raw):
                item = {h: raw[i] if i < len(raw) else None for i, h in enumerate(headers)}
                item["_sheet"] = ws.title
                rows.append(item)
    wb.close()
    return rows


def solve_table(question: str, tables: list[FileRecord], config: dict[str, Any]) -> str | None:
    if not tables:
        return None
    answer = _solve_correlation(question, tables)
    if answer:
        return answer
    conn = sqlite3.connect(":memory:")
    try:
        names = _load_file_tables(conn, tables)
        if not names:
            return None
        return _answer_with_select(question, conn, config, "tables")
    finally:
        conn.close()


def solve_sql(question: str, sql_records: list[FileRecord], config: dict[str, Any]) -> str | None:
    if not sql_records:
        return None
    conn = sqlite3.connect(":memory:")
    try:
        for record in sql_records:
            conn.executescript(record.abs_path.read_text(encoding="utf-8", errors="ignore"))
        return _answer_with_select(question, conn, config, "SQL database")
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _load_file_tables(conn: sqlite3.Connection, records: list[FileRecord]) -> list[str]:
    names: list[str] = []
    for index, record in enumerate(records):
        rows = table_rows(record)
        if not rows:
            continue
        table_name = _safe_table_name(record.abs_path.stem or f"table_{index + 1}", index)
        columns = _columns(rows)
        if not columns:
            continue
        conn.execute(
            f'CREATE TABLE "{table_name}" ({", ".join(f"{_quote(col)} TEXT" for col in columns)})'
        )
        conn.executemany(
            f'INSERT INTO "{table_name}" ({", ".join(_quote(col) for col in columns)}) '
            f'VALUES ({", ".join("?" for _ in columns)})',
            [[_cell(row.get(col)) for col in columns] for row in rows],
        )
        names.append(table_name)
    return names


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows[:200]:
        for key in row:
            clean = str(key).strip() or "column"
            seen.setdefault(clean, None)
    return list(seen)


def _cell(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def _solve_correlation(question: str, tables: list[FileRecord]) -> str | None:
    if "correlation" not in question.casefold() and "tương quan" not in question.casefold():
        return None
    quoted = re.findall(r'"([^"]+)"|“([^”]+)”', question)
    terms = [next(item for item in pair if item) for pair in quoted]
    if len(terms) < 2:
        return None
    left, right = terms[0], terms[1]
    for record in tables:
        rows = table_rows(record)
        xs: list[float] = []
        ys: list[float] = []
        for row in rows:
            keymap = {str(key).casefold().strip(): key for key in row}
            left_key = keymap.get(left.casefold().strip())
            right_key = keymap.get(right.casefold().strip())
            if left_key is None or right_key is None:
                continue
            x = _to_float(row.get(left_key))
            y = _to_float(row.get(right_key))
            if x is not None and y is not None:
                xs.append(x)
                ys.append(y)
        if len(xs) >= 2 and len(xs) == len(ys):
            mx, my = statistics.mean(xs), statistics.mean(ys)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
            den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
            if den:
                digits = 2
                match = re.search(r"rounded to (\d+)|(\d+)\s+decimal", question.casefold())
                if match:
                    digits = int(next(group for group in match.groups() if group))
                return f"{num / den:.{digits}f}"
    return None


def _safe_table_name(stem: str, index: int) -> str:
    clean = re.sub(r"\W+", "_", stem).strip("_").lower()
    if not clean or clean[0].isdigit():
        clean = f"table_{index + 1}_{clean}"
    return clean[:48]


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _answer_with_select(question: str, conn: sqlite3.Connection, config: dict[str, Any], source: str) -> str | None:
    schema = _schema(conn)
    if not schema:
        return None
    client = ModelClient(config, "text")
    if not client.available:
        return None
    prompt = (
        "You are a data analyst. Write one SQLite SELECT query that answers the question from the schema. "
        "Use only the listed tables and columns. Return JSON only, with key sql. "
        "If the answer cannot be computed from the schema, return {\"sql\": null}.\n\n"
        f"Question:\n{question}\n\nSchema from {source}:\n{schema}"
    )
    reply = client.chat([{"role": "user", "content": prompt}], timeout=90)
    sql = _extract_sql(reply)
    if not sql or not _read_only_select(sql):
        return None
    try:
        rows = conn.execute(sql).fetchmany(50)
    except sqlite3.Error:
        return None
    return _format_rows(rows)


def _schema(conn: sqlite3.Connection) -> str:
    lines: list[str] = []
    tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    for table in tables:
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({_quote(table)})")]
        sample = conn.execute(f"SELECT * FROM {_quote(table)} LIMIT 3").fetchall()
        lines.append(f"TABLE {table}({', '.join(columns)})")
        if sample:
            lines.append(f"SAMPLE {table}: {json.dumps(sample, ensure_ascii=False, default=str)}")
    return "\n".join(lines)


def _extract_sql(reply: str | None) -> str | None:
    if not reply:
        return None
    text = reply.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0)).get("sql")
            return str(value).strip() if value else None
        except json.JSONDecodeError:
            pass
    if text.casefold().startswith("select"):
        return text
    return None


def _read_only_select(sql: str) -> bool:
    stripped = sql.strip().rstrip(";")
    if not stripped.casefold().startswith("select"):
        return False
    blocked = ("insert", "update", "delete", "drop", "alter", "create", "attach", "pragma", "vacuum")
    return not any(re.search(rf"\b{word}\b", stripped, re.IGNORECASE) for word in blocked)


def _format_rows(rows: list[tuple[Any, ...]]) -> str | None:
    if not rows:
        return None
    if len(rows) == 1 and len(rows[0]) == 1:
        return compact_answer(str(rows[0][0]))
    return compact_answer(json.dumps(rows, ensure_ascii=False, default=str))
