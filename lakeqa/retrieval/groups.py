from __future__ import annotations

from fnmatch import fnmatch

from ..indexing.catalog import Catalog


def explicit_group(question: str, catalog: Catalog) -> tuple[str, list[str]] | None:
    folded = question.casefold().replace("\\", "/")
    for group_key, members in catalog.groups().items():
        prefix = group_key.split("*", 1)[0].rstrip("/._-").casefold()
        folder = group_key.split("/", 1)[0].casefold() if "/" in group_key else ""
        if prefix and prefix in folded or folder and folder in folded:
            return group_key, members
    return None


def collapse_evidence(paths: list[str], catalog: Catalog) -> list[str]:
    unique = list(dict.fromkeys(paths))
    selected = set(unique)
    for group_key, members in catalog.groups().items():
        if members and set(members).issubset(selected):
            unique = [path for path in unique if path not in members]
            unique.append(group_key)
            selected = set(unique)
    return unique

