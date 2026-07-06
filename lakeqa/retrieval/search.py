from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..indexing.catalog import load_units
from ..indexing.embeddings import EmbeddingClient, load_embeddings
from ..indexing.units import EvidenceUnit, units_for_record
from ..model_client import ModelClient
from ..models import Evidence, FileRecord
from ..text import normalize_text, tokens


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


def retrieve(
    question: str,
    records: list[FileRecord],
    workdir: Path,
    top_k: int = 8,
    config: dict[str, Any] | None = None,
) -> list[Evidence]:
    config = config or {}
    record_by_path = {record.path: record for record in records}
    units = load_units(workdir) or _fallback_units(records, workdir)
    units = [unit for unit in units if unit.path in record_by_path and unit.content.strip()]
    q_norm = normalize_text(question)
    explicit_terms = [
        normalize_text(next(item for item in phrase if item))
        for phrase in re.findall(r'"([^"]+)"|“([^”]+)”', question)
    ]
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
    q_tokens = [tok for tok in tokens(question) if len(tok) > 1]
    q_counts = Counter(q_tokens)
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
        if score > 0:
            scored.append(
                (
                    Evidence(
                        record,
                        score,
                        tuple(dict.fromkeys(reasons)),
                        unit.id,
                        unit.content,
                        {"kind": unit.kind, **unit.metadata},
                    ),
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
    return selected


def select_useful_evidences(
    question: str,
    answer: str,
    evidences: list[Evidence],
    config: dict[str, Any],
) -> list[Evidence]:
    if not evidences or answer == "Not enough data to answer.":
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
        matches = [record for record in records if term in normalize_text(record.path)]
        if len(matches) > 1:
            return sorted(matches, key=lambda record: record.path)
    return []
