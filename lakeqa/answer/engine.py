from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..contracts import AnswerRecord, RunConfig
from ..indexing.catalog import Catalog
from ..questions import infer_answer_contract, read_questions
from ..solver.budget import BudgetLedger
from ..solver.engine import Solver, UnresolvedQuestion
from .formatting import format_answer
from .checkpoint import CheckpointStore, run_signature
from .submission import write_submission_atomic


def answer_batch(
    questions_path: Path,
    lake_root: Path,
    workdir: Path,
    output_path: Path,
    config: RunConfig,
) -> dict[str, Any]:
    started = time.monotonic()
    questions = read_questions(questions_path)
    with Catalog(workdir) as catalog:
        if catalog.file_count() == 0:
            raise RuntimeError("Catalog is empty; run `lakeqa ingest` first")
        signature = run_signature(questions_path, config, catalog)
        checkpoints = CheckpointStore(workdir, signature)
        completed = checkpoints.load()
        ledger = BudgetLedger(config)
        solver = Solver(catalog, lake_root, workdir, config, ledger)
        solver.prepare_embeddings()
        errors: dict[str, str] = {}
        resumed = 0
        for question in questions:
            if question.id in completed:
                resumed += 1
                continue
            try:
                answer = solver.solve(question)
                checkpoints.append(answer)
                completed[question.id] = answer
            except UnresolvedQuestion as exc:
                errors[question.id] = str(exc)

        fallback_ids = [question.id for question in questions if question.id not in completed]
        ordered = [
            completed.get(question.id)
            or AnswerRecord(
                question.id,
                format_answer(
                    "Not enough data to answer.", infer_answer_contract(question.question)
                ),
                [],
                {"operation": "fallback", "error": errors.get(question.id, "unresolved")},
            )
            for question in questions
        ]
        write_submission_atomic(questions_path, output_path, lake_root, ordered)
        report = {
            "signature": signature,
            "questions": len(questions),
            "completed": len(completed),
            "resumed": resumed,
            "errors": errors,
            "fallback_ids": fallback_ids,
            "submission_complete": not fallback_ids,
            "submission": str(output_path),
            "model_calls": ledger.run_calls,
            "usage": ledger.usage,
            "elapsed_seconds": time.monotonic() - started,
            "traces": {item_id: item.trace for item_id, item in completed.items()},
        }
        checkpoints.write_report(report)
        return report
