from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import Evidence, FileRecord
from .text import is_abstention, normalize_text, tokens


def infer_question_contract(question: str, records: list[FileRecord] | None = None) -> dict[str, Any]:
    norm = normalize_text(question)
    contract: dict[str, Any] = {
        "language": _language(question),
        "answer_format": _answer_format(question),
        "modalities": _modalities(norm),
        "quoted_terms": _quoted_terms(question),
        "path_hints": _path_hints(question, records or []),
        "key_terms": _key_terms(question),
    }
    return {key: value for key, value in contract.items() if value}


def contract_block(contract: dict[str, Any]) -> str:
    if not contract:
        return ""
    labels = {
        "language": "Answer language",
        "answer_format": "Required answer format",
        "modalities": "Likely data modalities",
        "quoted_terms": "Exact terms to preserve",
        "path_hints": "Source or path hints",
        "key_terms": "Key original terms",
    }
    lines = ["Question contract:"]
    for key in ("language", "answer_format", "modalities", "quoted_terms", "path_hints", "key_terms"):
        value = contract.get(key)
        if not value:
            continue
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value)
        lines.append(f"- {labels[key]}: {value}")
    return "\n".join(lines)


def retrieval_query(question: str, contract: dict[str, Any], *, include_terms: bool = True) -> str:
    if not contract:
        return question
    lines = [question]
    if include_terms:
        quoted_terms = list(dict.fromkeys(contract.get("quoted_terms", [])))
        path_hints = list(dict.fromkeys(contract.get("path_hints", [])))
        if quoted_terms:
            lines.append("Quoted terms: " + ", ".join(str(item) for item in quoted_terms))
        if path_hints:
            lines.append("Source hints: " + ", ".join(str(item) for item in path_hints))
    key_terms = [
        term
        for term in dict.fromkeys(contract.get("key_terms", []))
        if term not in set(contract.get("quoted_terms", [])) and term not in set(contract.get("path_hints", []))
    ]
    if key_terms:
        lines.append("Key terms: " + ", ".join(str(item) for item in key_terms))
    return "\n".join(lines)


def retrieval_contract_query(question: str, contract: dict[str, Any], *, include_terms: bool = True) -> str:
    return retrieval_query(question, contract, include_terms=include_terms)


def solver_contract_question(
    question: str,
    contract: dict[str, Any],
    dependency_answers: dict[str, str] | None = None,
) -> str:
    lines = [question]
    block = contract_block(contract)
    if block:
        lines.extend(["", block])
        lines.append("Obey the required answer format and language exactly.")
    if dependency_answers:
        lines.extend(["", "Known intermediate answers:"])
        lines.extend(f"- {key}: {value}" for key, value in dependency_answers.items())
    return "\n".join(lines)


def repair_answer_format(
    question: str,
    answer: str,
    contract: dict[str, Any],
    evidences: list[Evidence],
    dependency_answers: dict[str, str] | None = None,
) -> str:
    fmt = contract.get("answer_format")
    repaired = answer.strip()
    if is_abstention(repaired):
        return repaired
    if fmt == "multiple_choice":
        mapped = _multiple_choice_label(question, repaired)
        if mapped:
            return mapped
    if fmt == "uppercase_name":
        repaired = _strip_parenthetical(repaired).upper()
    if fmt == "filename_or_path" and not _looks_like_filename(repaired):
        candidates = list((dependency_answers or {}).values())
        candidates.extend(ev.record.path for ev in evidences)
        for candidate in candidates:
            match = _filename_in_text(candidate)
            if match:
                return match
    if fmt in {"count", "numeric"}:
        match = re.search(r"-?\d+(?:\.\d+)?", repaired)
        if match:
            return match.group(0)
    return repaired


def evidence_matches_contract(evidence: Evidence, contract: dict[str, Any]) -> bool:
    path_norm = normalize_text(evidence.record.path.replace("/", " "))
    content_norm = normalize_text(evidence.content[:4000])
    haystack = f"{path_norm} {content_norm}"
    for term in contract.get("quoted_terms", []) + contract.get("path_hints", []):
        if normalize_text(term).replace("/", " ") in haystack:
            return True
    modalities = set(contract.get("modalities", []))
    if modalities and evidence.record.modality in modalities:
        return True
    key_terms = [term for term in contract.get("key_terms", []) if len(term) >= 3]
    if key_terms:
        hits = sum(1 for term in key_terms if normalize_text(term) in haystack)
        return hits >= min(2, len(key_terms))
    return True


def contract_score(evidence: Evidence, contract: dict[str, Any]) -> float:
    score = 0.0
    path_norm = normalize_text(evidence.record.path.replace("/", " "))
    content_norm = normalize_text(evidence.content[:4000])
    for term in contract.get("quoted_terms", []):
        term_norm = normalize_text(term).replace("/", " ")
        if term_norm and term_norm in path_norm:
            score += 80.0
        elif term_norm and term_norm in content_norm:
            score += 25.0
    for hint in contract.get("path_hints", []):
        hint_norm = normalize_text(hint).replace("/", " ")
        if hint_norm and hint_norm in path_norm:
            score += 60.0
    if evidence.record.modality in set(contract.get("modalities", [])):
        score += 20.0
    return score


def _language(question: str) -> str:
    if re.search(r"[\u4e00-\u9fff]", question):
        return "same as the Chinese question"
    if re.search(r"[ăâêôơưđĂÂÊÔƠƯĐáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", question):
        return "same as the Vietnamese question"
    return "same as the user question"


def _answer_format(question: str) -> str:
    norm = normalize_text(question)
    if re.search(r"(?m)^\s*[A-D]\s*[.)]", question) or re.search(r"\b[A-D]\s*[.)]\s*[^A-D]+", question):
        return "multiple_choice"
    if any(term in norm for term in ("uppercase", "chữ hoa", "chu hoa", "viết hoa", "viet hoa")):
        return "uppercase_name"
    if any(term in norm for term in ("how many", "bao nhiêu", "bao nhieu", "count", "số lượng", "so luong", "number of", "total number")):
        return "count"
    if any(term in norm for term in ("correlation", "coefficient", "pearson", "rounded to", "decimal places")):
        return "numeric"
    if any(term in norm for term in ("filename", "file name", "path", "file ", "tệp", "tep")):
        return "filename_or_path"
    if any(term in norm for term in ("show me pictures", "show pictures", "show photos", "xem ảnh", "xem anh")):
        return "filename_or_path"
    return "natural_language"


def _modalities(norm: str) -> list[str]:
    modalities: list[str] = []
    if any(term in norm for term in ("image", "picture", "photo", "ảnh", "anh", "hình", "hinh")):
        modalities.append("image")
    if any(term in norm for term in ("table", "spreadsheet", "csv", "xlsx", "sql", "average", "score")):
        modalities.append("table")
    if any(term in norm for term in ("audio", "transcript", "m4a", "mp3")):
        modalities.append("audio")
    return modalities


def _quoted_terms(question: str) -> list[str]:
    terms = []
    for match in re.findall(r'"([^"]+)"|“([^”]+)”|`([^`]+)`', question):
        terms.extend(item.strip() for item in match if item.strip())
    return list(dict.fromkeys(terms))


def _path_hints(question: str, records: list[FileRecord]) -> list[str]:
    norm = normalize_text(question).replace("\\", "/")
    hints = []
    folders = sorted({record.path.split("/")[0] for record in records if "/" in record.path})
    stems = sorted({Path(record.path).stem for record in records}, key=len, reverse=True)
    for item in [*folders, *stems[:200]]:
        item_norm = normalize_text(item).replace("\\", "/")
        if len(item_norm) >= 3 and item_norm in norm:
            hints.append(item)
    hints.extend(term for term in _quoted_terms(question) if "/" in term or "." in term or "_" in term)
    return list(dict.fromkeys(hints))


def _key_terms(question: str) -> list[str]:
    stop = {
        "the", "and", "for", "with", "from", "what", "which", "how", "many", "are",
        "is", "in", "of", "to", "a", "an", "answer", "question", "hãy", "hay",
        "là", "la", "của", "cua", "các", "cac", "cho", "tôi", "toi",
    }
    out = []
    for tok in tokens(question):
        if len(tok) >= 3 and tok not in stop:
            out.append(tok)
    return list(dict.fromkeys(out[:16]))


def _multiple_choice_label(question: str, answer: str) -> str | None:
    answer_norm = normalize_text(answer).strip(" .")
    options = re.findall(r"(?m)^\s*([A-D])\s*[.)]\s*(.+?)\s*$", question)
    if not options:
        options = re.findall(r"\b([A-D])\s*[.)]\s*([^A-D\n]+)", question)
    for label, value in options:
        value_norm = normalize_text(value).strip(" .")
        if answer_norm == normalize_text(label) or answer_norm == value_norm:
            return label.upper()
    return None


def _strip_parenthetical(value: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", value).strip()


def _looks_like_filename(value: str) -> bool:
    return bool(_filename_in_text(value))


def _filename_in_text(value: str) -> str | None:
    match = re.search(r"[\w./\\ -]+\.[A-Za-z0-9]{2,6}", value)
    if not match:
        return None
    return match.group(0).strip(" `\"'")
