from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import (
    contract_block,
    evidence_matches_contract,
    infer_question_contract,
    repair_answer_format,
    retrieval_contract_query,
    solver_contract_question,
)
from .model_client import ModelClient
from .models import Evidence, FileRecord
from .retrieval import retrieve, select_useful_evidences
from .solvers import solve
from .support import SupportDecision, judge_support
from .text import compact_answer, is_abstention, normalize_text, tokens


@dataclass(frozen=True)
class QueryNode:
    id: str
    question: str
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class NodeResult:
    node: QueryNode
    retrieval_query: str
    answer: str
    retrieved_evidences: list[Evidence] = field(default_factory=list)
    evidences: list[Evidence] = field(default_factory=list)
    attempts: int = 1
    retrieval_queries: tuple[str, ...] = ()


def answer_with_dag(
    question: str,
    records: list[FileRecord],
    workdir: Path,
    top_k: int,
    config: dict[str, Any],
) -> tuple[str, list[Evidence], dict[str, Any]]:
    contract = infer_question_contract(question, records)
    nodes, source = decompose_question(question, config, contract)
    max_attempts = max(1, int(config.get("decomposition", {}).get("max_attempts", 3)))
    results: dict[str, NodeResult] = {}
    ordered_results: list[NodeResult] = []
    for node in nodes:
        dependencies = [results[dep] for dep in node.depends_on if dep in results]
        dependency_answers = {
            result.node.id: result.answer
            for result in dependencies
            if not is_abstention(result.answer)
        }
        inherited_evidences = _merge_evidences(result.evidences for result in dependencies)
        solver_question = _solver_question(node, dependency_answers, contract)
        retrieved_evidences: list[Evidence] = []
        retrieval_queries: list[str] = []
        candidate_evidences = inherited_evidences
        answer = "Not enough data to answer."
        attempts = 0
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            retrieval_query = _retrieval_query(node, dependency_answers, question, contract, attempt)
            retrieval_queries.append(retrieval_query)
            retrieval_config = {**config, "_question_contract": contract}
            attempt_evidences = retrieve(
                retrieval_query,
                records,
                workdir,
                top_k=top_k * attempt,
                config=retrieval_config,
            )
            retrieved_evidences = _merge_evidences([retrieved_evidences, attempt_evidences])
            candidate_evidences = _merge_evidences([inherited_evidences, retrieved_evidences])
            answer = compact_answer(solve(solver_question, candidate_evidences, workdir, config))
            if not is_abstention(answer) and not _retrieval_drift(attempt_evidences, contract):
                break
        evidences = select_useful_evidences(solver_question, answer, candidate_evidences, config)
        answer = repair_answer_format(node.question, answer, contract, evidences, dependency_answers)
        answer, evidences, _support = _support_gate(
            solver_question,
            answer,
            contract,
            evidences or candidate_evidences,
            config,
        )
        result = NodeResult(
            node,
            retrieval_queries[-1],
            answer,
            retrieved_evidences,
            evidences,
            attempts,
            tuple(retrieval_queries),
        )
        results[node.id] = result
        ordered_results.append(result)

    final = ordered_results[-1] if ordered_results else NodeResult(
        QueryNode("final", question), question, "Not enough data to answer."
    )
    mixed_evidences = _mix_evidences(ordered_results)
    final_dependency_answers = {
        result.node.id: result.answer
        for result in ordered_results[:-1]
        if not is_abstention(result.answer)
    }
    final_answer = repair_answer_format(question, final.answer, contract, mixed_evidences, final_dependency_answers)
    fallback_result: NodeResult | None = None
    if is_abstention(final_answer):
        fallback_query = retrieval_contract_query(question, contract)
        fallback_config = {**config, "_question_contract": contract}
        fallback_retrieved = retrieve(
            fallback_query,
            records,
            workdir,
            top_k=top_k * max_attempts,
            config=fallback_config,
        )
        fallback_candidates = _merge_evidences([mixed_evidences, fallback_retrieved])
        fallback_question = solver_contract_question(question, contract, final_dependency_answers)
        fallback_answer = compact_answer(solve(fallback_question, fallback_candidates, workdir, config))
        fallback_evidences = select_useful_evidences(
            fallback_question,
            fallback_answer,
            fallback_candidates,
            config,
        )
        fallback_answer = repair_answer_format(
            question,
            fallback_answer,
            contract,
            fallback_evidences,
            final_dependency_answers,
        )
        fallback_answer, fallback_evidences, _support = _support_gate(
            fallback_question,
            fallback_answer,
            contract,
            fallback_evidences or fallback_candidates,
            config,
        )
        fallback_result = NodeResult(
            QueryNode("direct_fallback", question),
            fallback_query,
            fallback_answer,
            fallback_retrieved,
            fallback_evidences,
            1,
            (fallback_query,),
        )
        if not is_abstention(fallback_answer):
            final_answer = fallback_answer
            mixed_evidences = _merge_evidences([fallback_evidences, mixed_evidences])
    trace = {
        "decomposition_source": source,
        "contract": contract,
        "nodes": [
            {
                "id": result.node.id,
                "question": result.node.question,
                "depends_on": list(result.node.depends_on),
                "retrieval_query": result.retrieval_query,
                "retrieval_queries": list(result.retrieval_queries),
                "attempts": result.attempts,
                "answer": result.answer,
                "retrieved_evidences": [
                    {"path": ev.record.path, "score": ev.score, "reasons": list(ev.reasons)}
                    for ev in result.retrieved_evidences
                ],
                "evidences": [
                    {"path": ev.record.path, "score": ev.score, "reasons": list(ev.reasons)}
                    for ev in result.evidences
                ],
            }
            for result in ordered_results
        ],
    }
    if fallback_result:
        trace["fallback"] = {
            "id": fallback_result.node.id,
            "question": fallback_result.node.question,
            "retrieval_query": fallback_result.retrieval_query,
            "answer": fallback_result.answer,
            "retrieved_evidences": [
                {"path": ev.record.path, "score": ev.score, "reasons": list(ev.reasons)}
                for ev in fallback_result.retrieved_evidences
            ],
            "evidences": [
                {"path": ev.record.path, "score": ev.score, "reasons": list(ev.reasons)}
                for ev in fallback_result.evidences
            ],
        }
    return final_answer, mixed_evidences, trace


def decompose_question(
    question: str,
    config: dict[str, Any],
    contract: dict[str, Any] | None = None,
) -> tuple[list[QueryNode], str]:
    client = ModelClient(config, "text")
    if not client.available:
        return [QueryNode("final", question)], "fallback:no-text-model"
    max_nodes = int(config.get("decomposition", {}).get("max_nodes", 4))
    constraints = contract_block(contract or {})
    reply = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Decompose questions into a small DAG of answerable subqueries. Identify the intents of the question before anwsering (extract, list, calculate, compare,...)"
                    "Return only JSON with a 'nodes' array. Each node must have string fields "
                    "'id' and 'question', plus optional 'depends_on' as an array of earlier node ids. "
                    f"Use at most {max_nodes} nodes. Use one final node for the original answer. Keep node ids simple. "
                    "Do not mention files unless the user question mentions them. "
                    "Preserve the original language, named entities, source hints, and required answer format in every node. "
                    "Do not translate away terms that are likely to appear in the data lake."
                ),
            },
            {"role": "user", "content": f"{question}\n\n{constraints}" if constraints else question},
        ],
        timeout=int(config.get("decomposition", {}).get("timeout_seconds", 90)),
    )
    nodes = _parse_nodes(reply or "", question, max_nodes)
    if not nodes:
        return [QueryNode("final", question)], "fallback:bad-decomposition"
    if _decomposition_drifted(question, nodes, contract or {}):
        return [QueryNode("final", question)], "fallback:drifted-decomposition"
    return nodes, "llm"


def _parse_nodes(reply: str, original_question: str, max_nodes: int) -> list[QueryNode]:
    payload = _json_payload(reply)
    raw_nodes = payload.get("nodes") if isinstance(payload, dict) else None
    if not isinstance(raw_nodes, list):
        return []
    nodes: list[QueryNode] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_nodes):
        if not isinstance(item, dict):
            return []
        node_id = str(item.get("id") or f"n{index + 1}").strip()
        node_question = str(item.get("question") or "").strip()
        if not node_id or not node_question or node_id in seen:
            return []
        raw_deps = item.get("depends_on", [])
        if raw_deps is None:
            raw_deps = []
        if not isinstance(raw_deps, list):
            return []
        deps = tuple(str(dep).strip() for dep in raw_deps if str(dep).strip())
        mentioned_deps = tuple(previous for previous in seen if re.search(rf"\b{re.escape(previous)}\b", node_question))
        deps = tuple(dict.fromkeys([*deps, *mentioned_deps]))
        if any(dep not in seen for dep in deps):
            return []
        seen.add(node_id)
        nodes.append(QueryNode(node_id, node_question, deps))
    if len(nodes) > max_nodes:
        return []
    if nodes and nodes[-1].question.casefold() != original_question.casefold():
        if len(nodes) >= max_nodes:
            previous = tuple(node.id for node in nodes[:-1])
            last = nodes[-1]
            nodes[-1] = QueryNode(last.id, original_question, tuple(dict.fromkeys([*last.depends_on, *previous])))
            return nodes
        nodes.append(QueryNode("final", original_question, tuple(node.id for node in nodes)))
    return nodes


def _json_payload(reply: str) -> Any:
    try:
        return json.loads(reply)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def _decomposition_drifted(
    original_question: str,
    nodes: list[QueryNode],
    contract: dict[str, Any],
) -> bool:
    if not nodes:
        return True
    if _english_question(original_question):
        foreign_cues = {
            "welche", "welcher", "welches", "datenquelle", "enthält", "enthalt",
            "wie", "lautet", "wurden", "gelten", "identifiziert", "quelle",
            "quelle", "quelles", "cuál", "cual", "cuáles", "cuales",
        }
        for node in nodes:
            node_tokens = set(tokens(node.question))
            if node_tokens & foreign_cues:
                return True

    original_terms = [term for term in contract.get("key_terms", []) if len(term) >= 5]
    if not original_terms:
        return False
    aggregate = normalize_text(" ".join(node.question for node in nodes))
    missing = [term for term in original_terms if normalize_text(term) not in aggregate]
    return len(missing) > max(1, len(original_terms) // 2)


def _english_question(question: str) -> bool:
    return not re.search(r"[\u0080-\uffff]", question)


def _retrieval_query(
    node: QueryNode,
    dependency_answers: dict[str, str],
    original_question: str = "",
    contract: dict[str, Any] | None = None,
    attempt: int = 1,
) -> str:
    lines = [retrieval_contract_query(node.question, contract or {}, include_terms=attempt >= 2)]
    if attempt >= 2 and original_question and original_question.casefold() != node.question.casefold():
        lines.extend(["", f"Original question: {original_question}"])
    if attempt >= 3 and dependency_answers:
        lines.extend(["", "Known intermediate answers:"])
        lines.extend(f"- {key}: {value}" for key, value in dependency_answers.items())
    return "\n".join(lines)


def _solver_question(
    node: QueryNode,
    dependency_answers: dict[str, str],
    contract: dict[str, Any] | None = None,
) -> str:
    return solver_contract_question(node.question, contract or {}, dependency_answers)


def _retrieval_drift(evidences: list[Evidence], contract: dict[str, Any]) -> bool:
    if not evidences:
        return False
    if not any(contract.get(key) for key in ("quoted_terms", "path_hints", "modalities")):
        return False
    checked = evidences[: min(5, len(evidences))]
    return not any(evidence_matches_contract(evidence, contract) for evidence in checked)


def _support_gate(
    question: str,
    answer: str,
    contract: dict[str, Any],
    evidences: list[Evidence],
    config: dict[str, Any],
) -> tuple[str, list[Evidence], SupportDecision | None]:
    if not config.get("answering", {}).get("require_support", False):
        return answer, evidences, None
    if is_abstention(answer):
        return answer, [], None
    support = judge_support(question, contract, evidences, config, draft_answer=answer)
    if not support.supported:
        return "Not enough data to answer.", [], support
    selected: list[Evidence] = []
    for item in support.supporting_evidence_ids:
        index = int(item[1:])
        if index < len(evidences) and evidences[index] not in selected:
            selected.append(evidences[index])
    supported_answer = support.answer or answer
    supported_answer = repair_answer_format(question, supported_answer, contract, selected)
    return supported_answer, selected, support


def _mix_evidences(results: list[NodeResult]) -> list[Evidence]:
    mixed: list[Evidence] = []
    seen: set[tuple[str, str | None]] = set()
    ordered = list(reversed(results))
    max_len = max((len(result.evidences) for result in ordered), default=0)
    for index in range(max_len):
        for result in ordered:
            if index >= len(result.evidences):
                continue
            evidence = result.evidences[index]
            key = (evidence.record.path, evidence.unit_id)
            if key in seen:
                continue
            seen.add(key)
            mixed.append(evidence)
    return mixed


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
