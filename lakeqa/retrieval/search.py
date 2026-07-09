from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..contracts import contract_score
from ..indexing.catalog import load_units
from ..indexing.embeddings import EmbeddingClient, load_embeddings
from ..indexing.units import EvidenceUnit, units_for_record
from ..model_client import ModelClient
from ..models import Evidence, FileRecord
from ..text import is_abstention, normalize_text, tokens


def _record_text(record: FileRecord, workdir: Path) -> str:
    parts = [record.path.replace("/", " ")]
    if record.extracted_text_path:
        path = workdir / record.extracted_text_path
        if path.exists():
            parts.append(path.read_text(encoding="utf-8", errors="ignore")[:200_000])
    return "\n".join(parts)


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def _fallback_units(records: list[FileRecord], workdir: Path) -> list[EvidenceUnit]:
    units: list[EvidenceUnit] = []
    for record in records:
        units.extend(units_for_record(record, _record_text(record, workdir)))
    return units


def _source_scores(question: str, units: list[EvidenceUnit]) -> dict[str, float]:
    q_tokens = {tok for tok in tokens(question) if len(tok) >= 3}
    if not q_tokens:
        return {}

    source_text: dict[str, list[str]] = {}
    for unit in units:
        if unit.kind in {"file", "summary", "metadata"}:
            source_text.setdefault(unit.path, []).append(unit.content)

    scores: dict[str, float] = {}
    for path, parts in source_text.items():
        haystack = normalize_text(" ".join([path.replace("/", " "), *parts]))
        hits = sum(1 for tok in q_tokens if tok in haystack)
        if hits:
            scores[path] = min(20.0, hits * 4.0)
    return scores


def retrieve(
    question: str,
    records: list[FileRecord],
    workdir: Path,
    top_k: int = 8,
    config: dict[str, Any] | None = None,
    contract: dict[str, Any] | None = None,
) -> list[Evidence]:
    config = config or {}
    contract = contract or config.get("_question_contract") or {}
    record_by_path = {record.path: record for record in records}
    units = load_units(workdir) or _fallback_units(records, workdir)
    units = [unit for unit in units if unit.path in record_by_path and unit.content.strip()]
    q_norm = normalize_text(question)
    explicit_terms = [
        normalize_text(next(item for item in phrase if item))
        for phrase in re.findall(r'"([^"]+)"|“([^”]+)”', question)
    ]
    explicit_terms = _explicit_source_terms(question, contract)
    collection = _explicit_collection(explicit_terms, records)
    if collection:
        collection_limit = int(config.get("retrieval", {}).get("explicit_collection_limit", 80))
        return [
            Evidence(
                record,
                1000.0,
                ("explicit-collection",),
                None,
                record.path.replace("/", " "),
                {"kind": "file", "modality": record.modality},
            )
            for record in collection[:collection_limit]
        ]
    source_boosts = _source_boosts(explicit_terms, records)
    q_tokens = [tok for tok in tokens(question) if len(tok) > 1]
    q_counts = Counter(q_tokens)
    source_scores = _source_scores(question, units)
    unit_counts: dict[str, Counter[str]] = {}
    df: Counter[str] = Counter()
    for unit in units:
        counts = Counter(tokens(unit.content))
        unit_counts[unit.id] = counts
        df.update(set(counts))

    query_embedding = None
    stored_embeddings = load_embeddings(workdir / "index")
    if stored_embeddings:
        embedded = EmbeddingClient(config).embed([question])
        if embedded and len(embedded) == 1:
            query_embedding = embedded[0]

    n = max(len(units), 1)
    scored: list[tuple[Evidence, str]] = []
    for unit in units:
        record = record_by_path[unit.path]
        score = 0.0
        reasons: list[str] = []
        path_norm = normalize_text(record.path)
        folder_parts = path_norm.replace("\\", "/").split("/")
        for part in folder_parts:
            if part and part in q_norm:
                score += 25.0
                reasons.append(f"path:{part}")
        path_words = set(tokens(record.path.replace("/", " ")))
        stem_words = set(tokens(Path(record.path).stem))
        matched = stem_words & set(q_tokens)
        if matched:
            score += 8.0 * len(matched)
            reasons.append("filename")
        substring_hits = [word for word in path_words if len(word) >= 3 and word in q_norm]
        if substring_hits:
            score += 10.0 * len(substring_hits)
            reasons.append("path-token")
        source_boost = source_boosts.get(record.path)
        if source_boost:
            score += source_boost[0]
            reasons.append(source_boost[1])
        source_score = source_scores.get(unit.path, 0.0)
        if source_score:
            score += source_score
            reasons.append("source")
        initialism = "".join(tok[0] for tok in q_tokens if tok and tok[0].isalpha())
        if len(initialism) >= 3 and initialism in path_norm.replace("-", "").replace("_", ""):
            score += 35.0
            reasons.append("initialism")
        for phrase in re.findall(r'"([^"]+)"|“([^”]+)”', question):
            term = normalize_text(next(item for item in phrase if item))
            if term and term in path_norm:
                score += 50.0
                reasons.append(f"quoted:{term}")
        tfidf = 0.0
        counts = unit_counts[unit.id]
        for tok, qtf in q_counts.items():
            if tok in counts:
                tfidf += (math.log((n + 1) / (df[tok] + 1)) + 1) * qtf
        if tfidf:
            score += tfidf
            reasons.append("tfidf")
        if query_embedding and unit.id in stored_embeddings:
            similarity = _cosine(query_embedding, stored_embeddings[unit.id])
            if similarity > 0:
                score += similarity * 30.0
                reasons.append("embedding")
        candidate = Evidence(
            record,
            score,
            tuple(dict.fromkeys(reasons)),
            unit.id,
            unit.content,
            {"kind": unit.kind, **unit.metadata},
        )
        boost = contract_score(candidate, contract)
        if boost:
            score += boost
            reasons.append("contract")
            candidate = Evidence(
                record,
                score,
                tuple(dict.fromkeys(reasons)),
                unit.id,
                unit.content,
                {"kind": unit.kind, **unit.metadata},
            )
        if score > 0:
            scored.append(
                (
                    candidate,
                    unit.kind,
                )
            )

    scored.sort(key=lambda item: (-item[0].score, item[0].record.path, item[0].unit_id or ""))
    selected: list[Evidence] = []
    per_file: Counter[str] = Counter()
    per_file_limit = int(config.get("retrieval", {}).get("per_file_units", 3))
    for evidence, _kind in scored:
        if per_file[evidence.record.path] >= per_file_limit:
            continue
        selected.append(evidence)
        per_file[evidence.record.path] += 1
        if len(selected) >= top_k:
            break
    protected = [item for item in selected if any(reason.startswith("quoted:") for reason in item.reasons)]
    if len(protected) > top_k:
        return protected
    return _expand_page_siblings(selected, scored, record_by_path, top_k, config)


def select_useful_evidences(
    question: str,
    answer: str,
    evidences: list[Evidence],
    config: dict[str, Any],
) -> list[Evidence]:
    if not evidences or is_abstention(answer):
        return []
    client = ModelClient(config, "text")
    if not client.available:
        return evidences

    max_chars = int(config.get("retrieval", {}).get("max_context_chars", 12_000))
    items: list[str] = []
    used = 0
    for index, evidence in enumerate(evidences):
        content = evidence.content.strip() or evidence.record.path.replace("/", " ")
        piece = f"E{index}\nPATH: {evidence.record.path}\nCONTENT: {content}\n"
        remaining = max_chars - used
        if remaining <= 0:
            break
        items.append(piece[:remaining])
        used += len(items[-1])

    reply = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Select only the evidence that directly supports the answer. "
                    "Return JSON only as {\"evidence_ids\": [\"E0\", ...]}. "
                    "Use only listed IDs. Return an empty list when the answer has no support."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\nAnswer:\n{answer}\n\n"
                    "Candidate evidence:\n" + "\n".join(items)
                ),
            },
        ],
        timeout=int(config.get("decomposition", {}).get("timeout_seconds", 90)),
    )
    selected_ids = _selected_evidence_ids(reply)
    if selected_ids is None:
        return evidences
    selected: list[Evidence] = []
    for item in selected_ids:
        if not re.fullmatch(r"E\d+", item):
            continue
        index = int(item[1:])
        if index < len(evidences) and evidences[index] not in selected:
            selected.append(evidences[index])
    return selected if selected or not selected_ids else evidences


def _selected_evidence_ids(reply: str | None) -> list[str] | None:
    if not reply:
        return None
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    selected = payload.get("evidence_ids") if isinstance(payload, dict) else None
    if not isinstance(selected, list) or not all(isinstance(item, str) for item in selected):
        return None
    return selected


def _explicit_collection(terms: list[str], records: list[FileRecord]) -> list[FileRecord]:
    for term in terms:
        if not term:
            continue
        term = term.strip().strip("/\\")
        if not term or _has_file_extension(term):
            continue
        matches = [
            record
            for record in records
            if _folder_scope_matches(term, record.path)
        ]
        if len(matches) > 1:
            return sorted(matches, key=lambda record: record.path)
    return []


def _explicit_source_terms(question: str, contract: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for match in re.findall(r'"([^"]+)"|“([^”]+)”|`([^`]+)`', question):
        terms.extend(item for item in match if item)
    terms.extend(str(item) for item in contract.get("quoted_terms", []) if item)
    terms.extend(str(item) for item in contract.get("path_hints", []) if item)
    terms.extend(
        match.group(0)
        for match in re.finditer(
            r"\b[\w.-]+\.(?:csv|tsv|xlsx|xls|sql|pdf|jpg|jpeg|png|txt|docx|pptx|m4a|mp3)\b",
            question,
            flags=re.IGNORECASE,
        )
    )
    terms.extend(
        match.group(0)
        for match in re.finditer(r"\b[\w.-]*[_-][\w.-]+\b", question)
    )
    normalized = [normalize_text(term).replace("\\", "/") for term in terms if str(term).strip()]
    return list(dict.fromkeys(normalized))


def _source_boosts(terms: list[str], records: list[FileRecord]) -> dict[str, tuple[float, str]]:
    boosts: dict[str, tuple[float, str]] = {}
    for record in records:
        path_norm = normalize_text(record.path).replace("\\", "/")
        filename_norm = normalize_text(Path(record.path).name)
        stem_norm = normalize_text(Path(record.path).stem)
        parts = path_norm.split("/")
        for term in terms:
            term = term.strip().strip("/\\")
            if not term:
                continue
            score = 0.0
            reason = ""
            if _has_file_extension(term) and (term == filename_norm or path_norm.endswith("/" + term) or term == path_norm):
                score = 500.0
                reason = "exact-file"
            elif not _has_file_extension(term) and term == stem_norm:
                score = 250.0
                reason = "exact-stem"
            elif _folder_scope_matches(term, record.path):
                score = 180.0
                reason = "folder-scope"
            if score and score > boosts.get(record.path, (0.0, ""))[0]:
                boosts[record.path] = (score, reason)
    return boosts


def _has_file_extension(term: str) -> bool:
    return bool(re.search(r"\.[a-z0-9]{1,8}$", term, flags=re.IGNORECASE))


def _folder_scope_matches(term: str, path: str) -> bool:
    path_norm = normalize_text(path).replace("\\", "/")
    term_norm = normalize_text(term).replace("\\", "/").strip("/")
    if "/" in term_norm:
        return path_norm == term_norm or path_norm.startswith(term_norm + "/")
    parts = path_norm.split("/")[:-1]
    return term_norm in parts


def _expand_page_siblings(
    selected: list[Evidence],
    scored: list[tuple[Evidence, str]],
    record_by_path: dict[str, FileRecord],
    top_k: int,
    config: dict[str, Any],
) -> list[Evidence]:
    if len(selected) >= top_k and not any(_page_ref(ev.record.path) for ev in selected):
        return selected
    page_index: dict[tuple[str, int], FileRecord] = {}
    for record in record_by_path.values():
        ref = _page_ref(record.path)
        if ref:
            key, number = ref
            page_index[(key, number)] = record
    if not page_index:
        return selected

    best_scored: dict[str, Evidence] = {}
    scored_by_group: dict[str, list[Evidence]] = {}
    for evidence, _kind in scored:
        best_scored.setdefault(evidence.record.path, evidence)
        ref = _page_ref(evidence.record.path)
        if ref:
            scored_by_group.setdefault(ref[0], []).append(evidence)

    limit = max(0, int(config.get("retrieval", {}).get("page_neighbor_limit", 4)))
    if not limit:
        return selected
    expanded = list(selected)
    seen_paths = {evidence.record.path for evidence in selected}
    additions = 0
    index = 0
    while index < len(expanded):
        evidence = expanded[index]
        ref = _page_ref(evidence.record.path)
        if not ref or additions >= limit:
            index += 1
            continue
        key, number = ref
        for neighbor in (number - 1, number + 1):
            record = page_index.get((key, neighbor))
            if not record or additions >= limit or record.path in seen_paths:
                continue
            index += 1
            expanded.insert(index, _page_evidence(record, best_scored.get(record.path)))
            seen_paths.add(record.path)
            additions += 1
        index += 1

    if len(expanded) < top_k and additions < limit:
        for evidence in selected:
            ref = _page_ref(evidence.record.path)
            if not ref:
                continue
            for same_group in scored_by_group.get(ref[0], []):
                if len(expanded) >= top_k or additions >= limit:
                    break
                if same_group.record.path in seen_paths:
                    continue
                expanded.append(_page_evidence(same_group.record, same_group))
                seen_paths.add(same_group.record.path)
                additions += 1
    return expanded[:top_k]


def _page_ref(path: str) -> tuple[str, int] | None:
    normalized = path.replace("\\", "/")
    parent, _, name = normalized.rpartition("/")
    match = re.match(r"(?i)^(?P<prefix>.+?)[_-]page[-_](?P<number>\d+)\.(?:jpe?g|png)$", name)
    if not match:
        return None
    prefix = normalize_text(match.group("prefix"))
    key = f"{normalize_text(parent)}/{prefix}" if parent else prefix
    return key, int(match.group("number"))


def _page_evidence(record: FileRecord, scored: Evidence | None) -> Evidence:
    if scored:
        return Evidence(
            record,
            scored.score,
            tuple(dict.fromkeys([*scored.reasons, "page-sibling"])),
            scored.unit_id,
            scored.content,
            scored.metadata,
        )
    return Evidence(
        record,
        0.0,
        ("page-sibling",),
        None,
        record.path.replace("/", " "),
        {"kind": "file", "modality": record.modality},
    )
