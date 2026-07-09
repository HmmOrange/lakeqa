from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .contracts import (
    contract_score,
    infer_question_contract,
    repair_answer_format,
    retrieval_contract_query,
    retrieval_query,
    solver_contract_question,
)
from .models import Evidence, FileRecord
from .query_tools.common import filter_by_kind, scoped_records
from .query_tools.observations import solve_observation_query
from .query_tools.router import GENERAL_TOOL_ORDER, plan_query
from .retrieval import retrieve, select_useful_evidences
from .solvers import solve
from .solvers.categories import categorize_evidences
from .solvers.tables import solve_sql, solve_table
from .support import SupportDecision, judge_support
from .text import compact_answer, is_abstention, normalize_text


def answer_iteratively(
    question: str,
    records: list[FileRecord],
    workdir: Path,
    config: dict[str, Any],
) -> tuple[str, list[Evidence], dict[str, Any]]:
    contract = infer_question_contract(question, records)
    settings = config.get("answering", {}) if isinstance(config.get("answering"), dict) else {}
    max_attempts = max(1, int(settings.get("max_retrieval_attempts", 3)))
    initial_top_k = max(1, int(settings.get("initial_top_k", 24)))
    judge_top_k = max(1, int(settings.get("judge_top_k", 8)))
    final_top_k = max(1, int(settings.get("final_top_k", 8)))

    query = retrieval_contract_query(question, contract)
    evidence_pool: list[Evidence] = []
    trace_attempts: list[dict[str, Any]] = []
    final_support = SupportDecision(False, missing_information="No attempts were run.")

    for attempt in range(1, max_attempts + 1):
        retrieval_config = {**config, "_question_contract": contract}
        retrieved = retrieve(query, records, workdir, top_k=initial_top_k, config=retrieval_config)
        before = _evidence_keys(evidence_pool)
        evidence_pool = _rerank_evidences(_merge_evidences([evidence_pool, retrieved]), contract)
        judge_evidences = evidence_pool[:judge_top_k]
        solver_question = solver_contract_question(question, contract)
        draft_answer = compact_answer(solve(solver_question, judge_evidences, workdir, config))
        draft_for_support = None if is_abstention(draft_answer) else draft_answer
        if draft_for_support and _deterministic_structured_enabled(config):
            structured = _structured_tool_support(solver_question, draft_for_support, judge_evidences, config)
            if structured:
                answer = repair_answer_format(question, draft_for_support, contract, structured)
                trace_attempts.append(
                    {
                        "query": query,
                        "retrieved_evidences": [_trace_evidence(ev) for ev in retrieved],
                        "draft_answer": draft_for_support,
                        "support": {
                            "supported": True,
                            "answer": answer,
                            "supporting_evidence_ids": [],
                            "missing_information": "",
                            "retry_query": None,
                            "method": "deterministic_structured_tool",
                        },
                    }
                )
                trace = _trace(contract, trace_attempts, SupportDecision(True, answer=answer))
                return answer, structured[:final_top_k], trace
        if draft_for_support and _deterministic_general_tools_enabled(config) and _general_tool_plan(solver_question):
            support_evidences = _general_tool_evidences(solver_question, judge_evidences, workdir)
            if support_evidences:
                answer = repair_answer_format(question, draft_for_support, contract, support_evidences)
                trace_attempts.append(
                    {
                        "query": query,
                        "retrieved_evidences": [_trace_evidence(ev) for ev in retrieved],
                        "draft_answer": draft_for_support,
                        "support": {
                            "supported": True,
                            "answer": answer,
                            "supporting_evidence_ids": [],
                            "missing_information": "",
                            "retry_query": None,
                            "method": "deterministic_general_tool",
                        },
                    }
                )
                trace = _trace(contract, trace_attempts, SupportDecision(True, answer=answer))
                return answer, support_evidences[:final_top_k], trace
        support = judge_support(question, contract, judge_evidences, config, draft_answer=draft_for_support)
        if not support.supported and draft_for_support:
            computed_support = _computed_support(
                question,
                solver_question,
                contract,
                draft_for_support,
                judge_evidences,
                workdir,
                config,
            )
            if computed_support:
                support = computed_support
        final_support = support
        trace_attempts.append(
            {
                "query": query,
                "retrieved_evidences": [_trace_evidence(ev) for ev in retrieved],
                "draft_answer": draft_for_support,
                "support": _trace_support(support),
            }
        )
        if support.supported:
            support_evidences = _evidences_by_ids(judge_evidences, support.supporting_evidence_ids)
            answer = support.answer
            if not answer:
                answer = draft_for_support or compact_answer(solve(solver_question, support_evidences, workdir, config))
            answer = repair_answer_format(question, answer or "", contract, support_evidences)
            if not is_abstention(answer) and support_evidences:
                selected = select_useful_evidences(question, answer, support_evidences, config) or support_evidences
                trace = _trace(contract, trace_attempts, support)
                return answer, selected[:final_top_k], trace

        after = _evidence_keys(evidence_pool)
        if after == before:
            break
        query = _retry_query(question, contract, support)

    trace = _trace(contract, trace_attempts, final_support)
    return "Not enough data to answer.", [], trace


def _retry_query(question: str, contract: dict[str, Any], support: SupportDecision) -> str:
    lines = ["Original question:", question]
    quoted_terms = list(dict.fromkeys(contract.get("quoted_terms", [])))
    path_hints = list(dict.fromkeys(contract.get("path_hints", [])))
    if quoted_terms or path_hints:
        lines.extend(["", "Must preserve source hints:"])
        if quoted_terms:
            lines.append("quoted terms: " + ", ".join(str(item) for item in quoted_terms))
        if path_hints:
            lines.append("path hints: " + ", ".join(str(item) for item in path_hints))
    if support.missing_information:
        lines.extend(["", "Missing information:", support.missing_information.strip()])
    retry_hint = _clean_retry_hint(support.retry_query)
    if retry_hint:
        lines.extend(["", "Support retry hint:", retry_hint])
    return retrieval_query("\n".join(lines), contract)


def _clean_retry_hint(value: str | None) -> str:
    if not value:
        return ""
    hint = value.strip()
    hint = re.sub(r"(?i)\bplease\s+(?:provide|find|look for|search for)\b[:\s,.-]*", "", hint)
    hint = re.sub(r"(?i)\b(?:provide|find|look for|search for)\s+(?:more\s+)?(?:relevant\s+)?(?:evidence|information|data|context)\b[:\s,.-]*", "", hint)
    return hint.strip(" \t\r\n:;,.")


def _general_tool_plan(question: str) -> bool:
    plan = plan_query(question)
    return bool(plan.primary_tool_names and plan.primary_tool_names[0] in GENERAL_TOOL_ORDER)


def _general_tool_evidences(question: str, evidences: list[Evidence], workdir: Path) -> list[Evidence]:
    records = filter_by_kind(question, scoped_records(question, evidences, workdir))
    by_path = {evidence.record.path: evidence for evidence in evidences}
    out = []
    for record in records:
        out.append(by_path.get(record.path) or Evidence(record, 1.0, ("general-tool",)))
    return out


def _deterministic_structured_enabled(config: dict[str, Any]) -> bool:
    settings = config.get("solvers", {}) if isinstance(config.get("solvers"), dict) else {}
    return bool(settings.get("deterministic_structured"))


def _deterministic_general_tools_enabled(config: dict[str, Any]) -> bool:
    settings = config.get("solvers", {}) if isinstance(config.get("solvers"), dict) else {}
    return bool(settings.get("deterministic_general_tools"))


def _structured_tool_support(
    question: str,
    draft_answer: str,
    evidences: list[Evidence],
    config: dict[str, Any],
) -> list[Evidence]:
    categories = categorize_evidences(evidences)
    answer = solve_sql(question, categories.sql, config) if categories.sql else None
    records = categories.sql
    if is_abstention(answer) and categories.tables:
        answer = solve_table(question, categories.tables, config)
        records = categories.tables
    if is_abstention(answer) or compact_answer(answer or "") != compact_answer(draft_answer):
        return []
    by_path = {evidence.record.path: evidence for evidence in evidences}
    return [by_path.get(record.path) or Evidence(record, 1.0, ("structured-tool",)) for record in records]


def _computed_support(
    question: str,
    solver_question: str,
    contract: dict[str, Any],
    draft_answer: str,
    evidences: list[Evidence],
    workdir: Path,
    config: dict[str, Any],
) -> SupportDecision | None:
    repaired_draft = repair_answer_format(question, draft_answer, contract, evidences)
    observation = _computed_observation_support(question, solver_question, contract, repaired_draft, evidences, workdir, config)
    if observation:
        return observation
    structured = _computed_structured_support(question, solver_question, contract, repaired_draft, evidences, config)
    if structured:
        return structured
    return None


def _computed_observation_support(
    question: str,
    solver_question: str,
    contract: dict[str, Any],
    repaired_draft: str,
    evidences: list[Evidence],
    workdir: Path,
    config: dict[str, Any],
) -> SupportDecision | None:
    plan = plan_query(question)
    if "observation_query" not in plan.primary_tool_names:
        return None
    if not _has_explicit_scope(contract, evidences):
        return None
    answer = solve_observation_query(solver_question, evidences, workdir, config)
    if not _same_repaired_answer(question, answer, repaired_draft, contract, evidences):
        return None
    records = filter_by_kind(question, scoped_records(question, evidences, workdir))
    ids = _evidence_ids_for_paths(evidences, [record.path for record in records])
    if not ids:
        return None
    return SupportDecision(True, repaired_draft, ids)


def _computed_structured_support(
    question: str,
    solver_question: str,
    contract: dict[str, Any],
    repaired_draft: str,
    evidences: list[Evidence],
    config: dict[str, Any],
) -> SupportDecision | None:
    candidates = _scoped_structured_evidences(question, contract, evidences)
    if not candidates:
        return None
    matches: list[Evidence] = []
    for evidence in candidates:
        record = evidence.record
        answer = solve_sql(solver_question, [record], config) if record.path.casefold().endswith(".sql") else solve_table(solver_question, [record], config)
        if _same_repaired_answer(question, answer, repaired_draft, contract, [evidence]):
            matches.append(evidence)
    if not matches:
        return None
    return SupportDecision(True, repaired_draft, [f"E{evidences.index(evidence)}" for evidence in matches])


def _scoped_structured_evidences(question: str, contract: dict[str, Any], evidences: list[Evidence]) -> list[Evidence]:
    structured = [
        evidence
        for evidence in evidences
        if evidence.record.modality == "table" or evidence.record.path.casefold().endswith(".sql")
    ]
    if not structured:
        return []
    hints = [normalize_text(term).replace("\\", "/") for term in contract.get("path_hints", []) if term]
    if hints:
        structured = [
            evidence
            for evidence in structured
            if any(hint in normalize_text(evidence.record.path).replace("\\", "/") for hint in hints)
        ]
    quoted_terms = [term for term in contract.get("quoted_terms", []) if term]
    explicit = bool(hints) or len(quoted_terms) >= 2
    if not explicit and contract.get("answer_format") == "multiple_choice" and len({ev.record.path for ev in structured}) == 1:
        explicit = True
    if not explicit:
        return []
    by_path: dict[str, Evidence] = {}
    for evidence in structured:
        by_path.setdefault(evidence.record.path, evidence)
    return list(by_path.values())[:4]


def _has_explicit_scope(contract: dict[str, Any], evidences: list[Evidence]) -> bool:
    if any("explicit-collection" in evidence.reasons for evidence in evidences):
        return True
    terms = [*contract.get("quoted_terms", []), *contract.get("path_hints", [])]
    if not terms:
        return False
    for evidence in evidences:
        path = normalize_text(evidence.record.path).replace("\\", "/")
        if any(normalize_text(term).replace("\\", "/") in path for term in terms):
            return True
    return False


def _same_repaired_answer(
    question: str,
    answer: str | None,
    repaired_draft: str,
    contract: dict[str, Any],
    evidences: list[Evidence],
) -> bool:
    if is_abstention(answer):
        return False
    repaired = repair_answer_format(question, compact_answer(answer or ""), contract, evidences)
    return normalize_text(compact_answer(repaired)) == normalize_text(compact_answer(repaired_draft))


def _evidence_ids_for_paths(evidences: list[Evidence], paths: list[str]) -> list[str]:
    wanted = set(paths)
    ids = []
    for index, evidence in enumerate(evidences):
        if evidence.record.path in wanted and f"E{index}" not in ids:
            ids.append(f"E{index}")
    return ids


def _rerank_evidences(evidences: list[Evidence], contract: dict[str, Any]) -> list[Evidence]:
    indexed = list(enumerate(evidences))
    indexed.sort(
        key=lambda item: (
            -(item[1].score + contract_score(item[1], contract)),
            item[0],
            item[1].record.path,
            item[1].unit_id or "",
        )
    )
    return [evidence for _index, evidence in indexed]


def _merge_evidences(groups: Iterable[Iterable[Evidence]]) -> list[Evidence]:
    merged: list[Evidence] = []
    seen: set[tuple[str, str | None]] = set()
    for group in groups:
        for evidence in group:
            key = (evidence.record.path, evidence.unit_id)
            if key in seen:
                continue
            seen.add(key)
            merged.append(evidence)
    return merged


def _evidence_keys(evidences: list[Evidence]) -> tuple[tuple[str, str | None], ...]:
    return tuple((evidence.record.path, evidence.unit_id) for evidence in evidences)


def _evidences_by_ids(evidences: list[Evidence], ids: list[str]) -> list[Evidence]:
    selected: list[Evidence] = []
    for item in ids:
        index = int(item[1:])
        if index < len(evidences) and evidences[index] not in selected:
            selected.append(evidences[index])
    return selected


def _trace(contract: dict[str, Any], attempts: list[dict[str, Any]], support: SupportDecision) -> dict[str, Any]:
    return {
        "mode": "iterative",
        "contract": contract,
        "attempts": attempts,
        "final_support": _trace_support(support),
    }


def _trace_evidence(evidence: Evidence) -> dict[str, Any]:
    return {"path": evidence.record.path, "score": evidence.score, "reasons": list(evidence.reasons)}


def _trace_support(support: SupportDecision) -> dict[str, Any]:
    return {
        "supported": support.supported,
        "answer": support.answer,
        "supporting_evidence_ids": support.supporting_evidence_ids,
        "missing_information": support.missing_information,
        "retry_query": support.retry_query,
    }
