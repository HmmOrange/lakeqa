from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb


class UnsafeQuery(ValueError):
    pass


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def ensure_readonly_select(sql: str) -> str:
    stripped = sql.strip().rstrip(";").strip()
    if ";" in stripped:
        raise UnsafeQuery("Only one SQL statement is allowed")
    if not re.match(r"^(SELECT|WITH)\b", stripped, re.IGNORECASE):
        raise UnsafeQuery("Only SELECT/CTE queries are allowed")
    forbidden = re.search(
        r"\b(ATTACH|COPY|CREATE|DELETE|DROP|EXPORT|IMPORT|INSERT|INSTALL|LOAD|PRAGMA|UPDATE|CALL)\b",
        stripped,
        re.IGNORECASE,
    )
    if forbidden:
        raise UnsafeQuery(f"Forbidden SQL keyword: {forbidden.group(1)}")
    return stripped


def execute_readonly_sql(sql: str, parquet_sources: dict[str, Path]) -> list[dict[str, Any]]:
    query = ensure_readonly_select(sql)
    connection = duckdb.connect()
    try:
        for view_name, source in parquet_sources.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", view_name):
                raise UnsafeQuery(f"Invalid view name: {view_name}")
            connection.execute(
                f"CREATE VIEW {quote_identifier(view_name)} AS SELECT * FROM read_parquet(?)", [str(source)]
            )
        cursor = connection.execute(query)
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
    finally:
        connection.close()


def csv_correlation(path: Path, first_column: str, second_column: str) -> float:
    connection = duckdb.connect()
    try:
        query = (
            f"SELECT corr(TRY_CAST({quote_identifier(first_column)} AS DOUBLE), "
            f"TRY_CAST({quote_identifier(second_column)} AS DOUBLE)) "
            "FROM read_csv_auto(?, header=true, ignore_errors=true)"
        )
        result = connection.execute(query, [str(path)]).fetchone()[0]
        if result is None:
            raise ValueError("Correlation could not be computed")
        return float(result)
    finally:
        connection.close()

