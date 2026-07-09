from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .contracts import contract_block
from .model_client import ModelClient
from .models import Evidence
from .text import normalize_text, tokens


@dataclass(frozen=True)
class SupportDecision:
    supported: bool
    answer: str | None = None
    supporting_evidence_ids: list[str] = field(default_factory=list)
    missing_information: str = ""
    retry_query: str | None = None


def judge_support(
    question: str,
    contract: dict[str, Any],
    evidences: list[Evidence],
    config: dict[str, Any],
    draft_answer: str | None = None,
) -> SupportDecision:
    if not evidences:
        return SupportDecision(False, missing_information="No candidate evidence was retrieved.")

    client = ModelClient(config, "text")
    if not client.available:
        return _fallback_support(question, evidences, draft_answer)

    context = _support_context(evidences, int(config.get("retrieval", {}).get("max_context_chars", 12_000)))
    draft = f"\nDraft answer:\n{draft_answer}\n" if draft_answer else ""
    reply = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Judge whether the candidate evidence explicitly supports answering the question. "
                    "Use only the provided evidence. Prefer exact, minimal answers copied or directly derived from evidence. "
                    "Return JSON only with keys: supported, answer, supporting_evidence_ids, missing_information, retry_query. "
                    "Set supported=false unless the answer is directly supported by one or more listed evidence IDs. "
                    "Use evidence IDs exactly as E0, E1, etc."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n{contract_block(contract)}\n"
                    f"{draft}\nCandidate evidence:\n{context}"
                ),
            },
        ],
        timeout=int(config.get("decomposition", {}).get("timeout_seconds", 90)),
    )
    decision = _parse_support_reply(reply or "", len(evidences))
    if decision is None:
        return _fallback_support(question, evidences, draft_answer)
    return decision


def _parse_support_reply(reply: str, evidence_count: int) -> SupportDecision | None:
    payload: Any
    try:
        payload = json.loads(reply)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None

    raw_ids = payload.get("supporting_evidence_ids") or []
    if not isinstance(raw_ids, list):
        raw_ids = []
    ids: list[str] = []
    for item in raw_ids:
        text = str(item).strip()
        if not re.fullmatch(r"E\d+", text):
            continue
        if int(text[1:]) >= evidence_count:
            continue
        if text not in ids:
            ids.append(text)

    answer = payload.get("answer")
    answer_text = str(answer).strip() if answer not in (None, "") else None
    supported = bool(payload.get("supported")) and bool(ids)
    if not supported:
        answer_text = None
    retry = payload.get("retry_query")
    return SupportDecision(
        supported=supported,
        answer=answer_text,
        supporting_evidence_ids=ids if supported else [],
        missing_information=str(payload.get("missing_information") or "").strip(),
        retry_query=str(retry).strip() if retry not in (None, "") else None,
    )


def _support_context(evidences: list[Evidence], limit: int) -> str:
    parts: list[str] = []
    used = 0
    for index, evidence in enumerate(evidences):
        text = evidence.content.strip() or evidence.record.path.replace("/", " ")
        piece = f"E{index}\nPATH: {evidence.record.path}\nCONTENT:\n{text}\n"
        remaining = limit - used
        if remaining <= 0:
            break
        parts.append(piece[:remaining])
        used += len(parts[-1])
    return "\n".join(parts)


def _fallback_support(
    question: str,
    evidences: list[Evidence],
    draft_answer: str | None,
) -> SupportDecision:
    if not draft_answer:
        return SupportDecision(False, missing_information="Support judge model is unavailable.")
    q_terms = _important_terms(question)
    answer_terms = _important_terms(draft_answer)
    if not q_terms or not answer_terms:
        return SupportDecision(False, missing_information="Insufficient lexical signal for fallback support.")
    for index, evidence in enumerate(evidences):
        haystack = normalize_text(f"{evidence.record.path} {evidence.content}")
        q_hits = sum(1 for term in q_terms if term in haystack)
        answer_hits = sum(1 for term in answer_terms if term in haystack)
        if q_hits >= min(3, len(q_terms)) and answer_hits >= min(2, len(answer_terms)):
            return SupportDecision(True, draft_answer, [f"E{index}"])
    return SupportDecision(False, missing_information="Draft answer was not lexically supported by evidence.")


def _important_terms(value: str) -> list[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "what", "which",
        "how", "many", "are", "was", "were", "answer", "question", "not",
        "enough", "data", "to",
    }
    out = []
    for token in tokens(value):
        if len(token) >= 3 and token not in stop:
            out.append(token)
    return list(dict.fromkeys(out[:12]))
