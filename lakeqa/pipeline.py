from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .contracts import infer_question_contract
from .indexing import load_index
from .decomposition import answer_with_dag
from .iterative import answer_iteratively
from .models import Answer
from .progress import ProgressBar
from .questions import read_questions
from .retrieval import retrieve
from .solvers import solve
from .submission import write_submission


def answer_batch(questions_path: Path, lake: Path, workdir: Path, output: Path, config: dict) -> dict[str, object]:
    records = load_index(workdir)
    questions = read_questions(questions_path)
    top_k = int(config.get("retrieval", {}).get("top_k", 8))
    concurrency = max(1, int(config.get("concurrency", 5)))
    answers: list[Answer | None] = [None] * len(questions)
    details: list[dict[str, object] | None] = [None] * len(questions)
    progress = ProgressBar("Answering questions", len(questions))

    def answer_question(question):
        mode = str(config.get("answering", {}).get("mode", "")).strip().casefold()
        if mode == "iterative":
            answer, evidences, trace = answer_iteratively(question.text, records, workdir, config)
        elif mode == "dag" or (not mode and config.get("decomposition", {}).get("enabled", True)):
            answer, evidences, trace = answer_with_dag(question.text, records, workdir, top_k, config)
        else:
            contract = infer_question_contract(question.text, records)
            retrieval_config = {**config, "_question_contract": contract}
            evidences = retrieve(question.text, records, workdir, top_k=top_k, config=retrieval_config)
            answer = solve(question.text, evidences, workdir, config)
            trace = {"contract": contract}
        protected = [ev for ev in evidences if any(reason.startswith("quoted:") for reason in ev.reasons)]
        output_evidences = protected if protected else evidences[: max(1, min(5, len(evidences)))]
        ev_paths = list(dict.fromkeys(ev.record.path for ev in output_evidences))
        detail = {
            "id": question.id,
            "question": question.text,
            "answer": answer,
            "evidences": ev_paths,
            "scores": [(ev.record.path, ev.score, ev.reasons) for ev in evidences],
        }
        if trace:
            detail["dag"] = trace
        return Answer(question.id, answer, ev_paths), detail

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(answer_question, question): index for index, question in enumerate(questions)}
        for future in as_completed(futures):
            index = futures[future]
            answer, detail = future.result()
            answers[index] = answer
            details[index] = detail
            progress.update()
    progress.close()
    ordered_answers = [answer for answer in answers if answer is not None]
    ordered_details = [detail for detail in details if detail is not None]
    write_submission(questions_path, output, lake, ordered_answers)
    _write_retrieval_audit(output, ordered_details)
    return {"questions": len(questions), "output": str(output), "details": ordered_details}


def _write_retrieval_audit(output: Path, details: list[dict[str, object]]) -> None:
    run_dir = output.parent
    if str(run_dir) in {"", "."}:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    entries = [_audit_entry(detail) for detail in details]
    (run_dir / "retrieval_audit.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "retrieval_audit.md").write_text(_audit_markdown(entries), encoding="utf-8")


def _audit_entry(detail: dict[str, object]) -> dict[str, object]:
    trace = detail.get("dag") if isinstance(detail.get("dag"), dict) else {}
    contract = trace.get("contract", {}) if isinstance(trace, dict) else {}
    entry: dict[str, object] = {
        "id": detail.get("id"),
        "question": detail.get("question"),
        "quoted_terms": contract.get("quoted_terms", []) if isinstance(contract, dict) else [],
        "path_hints": contract.get("path_hints", []) if isinstance(contract, dict) else [],
        "final_evidence": detail.get("evidences", []),
        "answer": detail.get("answer"),
        "attempts": [],
    }
    attempts: list[dict[str, object]] = []
    if isinstance(trace, dict) and isinstance(trace.get("attempts"), list):
        raw_attempts = trace["attempts"]
        for index, attempt in enumerate(raw_attempts):
            if not isinstance(attempt, dict):
                continue
            support = attempt.get("support") if isinstance(attempt.get("support"), dict) else {}
            attempts.append(
                {
                    "query": attempt.get("query"),
                    "top_retrieved": _audit_evidences(attempt.get("retrieved_evidences")),
                    "support": support,
                    "draft_answer": attempt.get("draft_answer"),
                    "retry_query": support.get("retry_query") if isinstance(support, dict) else None,
                    "next_query": raw_attempts[index + 1].get("query")
                    if index + 1 < len(raw_attempts) and isinstance(raw_attempts[index + 1], dict)
                    else None,
                }
            )
    elif isinstance(trace, dict) and isinstance(trace.get("nodes"), list):
        for node in trace["nodes"]:
            if not isinstance(node, dict):
                continue
            attempts.append(
                {
                    "query": node.get("retrieval_query"),
                    "queries": node.get("retrieval_queries", []),
                    "top_retrieved": _audit_evidences(node.get("retrieved_evidences")),
                    "support": None,
                    "draft_answer": node.get("answer"),
                    "retry_query": None,
                }
            )
        fallback = trace.get("fallback")
        if isinstance(fallback, dict):
            attempts.append(
                {
                    "query": fallback.get("retrieval_query"),
                    "top_retrieved": _audit_evidences(fallback.get("retrieved_evidences")),
                    "support": None,
                    "draft_answer": fallback.get("answer"),
                    "retry_query": None,
                }
            )
    else:
        attempts.append(
            {
                "query": detail.get("question"),
                "top_retrieved": _audit_scores(detail.get("scores")),
                "support": None,
                "draft_answer": detail.get("answer"),
                "retry_query": None,
            }
        )
    entry["attempts"] = attempts
    return entry


def _audit_evidences(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    out = []
    for item in value[:20]:
        if isinstance(item, dict):
            out.append(
                {
                    "path": item.get("path"),
                    "score": item.get("score"),
                    "reasons": item.get("reasons", []),
                }
            )
    return out


def _audit_scores(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    out = []
    for item in value[:20]:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            out.append({"path": item[0], "score": item[1], "reasons": list(item[2])})
    return out


def _audit_markdown(entries: list[dict[str, object]]) -> str:
    lines = ["# Retrieval Audit", ""]
    for entry in entries:
        lines.extend(
            [
                f"## {entry.get('id')}",
                "",
                f"Question: {entry.get('question')}",
                f"Quoted terms: {', '.join(str(item) for item in entry.get('quoted_terms', [])) or '-'}",
                f"Path hints: {', '.join(str(item) for item in entry.get('path_hints', [])) or '-'}",
                f"Final evidence: {', '.join(str(item) for item in entry.get('final_evidence', [])) or '-'}",
                f"Answer: {entry.get('answer')}",
                "",
            ]
        )
        for index, attempt in enumerate(entry.get("attempts", []), start=1):
            if not isinstance(attempt, dict):
                continue
            lines.extend([f"### Attempt {index}", "", "```text", str(attempt.get("query") or ""), "```", ""])
            lines.append("| Rank | Path | Score | Reasons |")
            lines.append("| --- | --- | ---: | --- |")
            for rank, evidence in enumerate(attempt.get("top_retrieved", []), start=1):
                if not isinstance(evidence, dict):
                    continue
                reasons = ", ".join(str(item) for item in evidence.get("reasons", []))
                lines.append(f"| {rank} | {evidence.get('path')} | {evidence.get('score')} | {reasons} |")
            lines.extend(
                [
                    "",
                    f"Draft answer: {attempt.get('draft_answer')}",
                    f"Support decision: {attempt.get('support')}",
                    f"Retry query: {attempt.get('retry_query') or attempt.get('next_query') or '-'}",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"
