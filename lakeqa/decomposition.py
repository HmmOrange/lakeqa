from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model_client import ModelClient
from .models import Evidence, FileRecord
from .retrieval import retrieve, select_useful_evidences
from .solvers import solve
from .text import compact_answer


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


def answer_with_dag(
    question: str,
    records: list[FileRecord],
    workdir: Path,
    top_k: int,
    config: dict[str, Any],
) -> tuple[str, list[Evidence], dict[str, Any]]:
    nodes, source = decompose_question(question, config)
    results: dict[str, NodeResult] = {}
    ordered_results: list[NodeResult] = []
    for node in nodes:
        dependencies = [results[dep] for dep in node.depends_on if dep in results]
        dependency_answers = {
            result.node.id: result.answer
            for result in dependencies
            if result.answer != "Not enough data to answer."
        }
        retrieval_query = _retrieval_query(node, dependency_answers)
        retrieved_evidences = retrieve(retrieval_query, records, workdir, top_k=top_k, config=config)
        inherited_evidences = _merge_evidences(result.evidences for result in dependencies)
        candidate_evidences = _merge_evidences([inherited_evidences, retrieved_evidences])
        solver_question = _solver_question(node, dependency_answers)
        answer = compact_answer(solve(solver_question, candidate_evidences, workdir, config))
        evidences = select_useful_evidences(solver_question, answer, candidate_evidences, config)
        result = NodeResult(node, retrieval_query, answer, retrieved_evidences, evidences)
        results[node.id] = result
        ordered_results.append(result)

    final = ordered_results[-1] if ordered_results else NodeResult(
        QueryNode("final", question), question, "Not enough data to answer."
    )
    mixed_evidences = _mix_evidences(ordered_results)
    trace = {
        "decomposition_source": source,
        "nodes": [
            {
                "id": result.node.id,
                "question": result.node.question,
                "depends_on": list(result.node.depends_on),
                "retrieval_query": result.retrieval_query,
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
    return final.answer, mixed_evidences, trace


def decompose_question(question: str, config: dict[str, Any]) -> tuple[list[QueryNode], str]:
    client = ModelClient(config, "text")
    if not client.available:
        return [QueryNode("final", question)], "fallback:no-text-model"
    max_nodes = int(config.get("decomposition", {}).get("max_nodes", 4))
    reply = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Decompose data-lake questions into a small DAG of answerable subqueries. "
                    "Return only JSON with a 'nodes' array. Each node must have string fields "
                    "'id' and 'question', plus optional 'depends_on' as an array of earlier node ids. "
                    f"Use at most {max_nodes} nodes. Use one final node for the original answer. Keep node ids simple. "
                    "Do not mention files unless the user question mentions them."
                ),
            },
            {"role": "user", "content": question},
        ],
        timeout=int(config.get("decomposition", {}).get("timeout_seconds", 90)),
    )
    nodes = _parse_nodes(reply or "", question, max_nodes)
    if not nodes:
        return [QueryNode("final", question)], "fallback:bad-decomposition"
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


def _retrieval_query(node: QueryNode, dependency_answers: dict[str, str]) -> str:
    return node.question


def _solver_question(node: QueryNode, dependency_answers: dict[str, str]) -> str:
    if not dependency_answers:
        return node.question
    lines = [node.question, "", "Known intermediate answers:"]
    lines.extend(f"- {key}: {value}" for key, value in dependency_answers.items())
    return "\n".join(lines)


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
