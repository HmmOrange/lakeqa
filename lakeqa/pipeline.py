from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .indexing import load_index
from .decomposition import answer_with_dag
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
    answers: list[Answer] = []
    details = []
    progress = ProgressBar("Answering questions", len(questions))

    def answer_question(question):
        if config.get("decomposition", {}).get("enabled", True):
            answer, evidences, trace = answer_with_dag(question.text, records, workdir, top_k, config)
        else:
            evidences = retrieve(question.text, records, workdir, top_k=top_k, config=config)
            answer = solve(question.text, evidences, workdir, config)
            trace = None
        protected = [ev for ev in evidences if any(reason.startswith("quoted:") for reason in ev.reasons)]
        output_evidences = protected if protected else evidences[: max(1, min(5, len(evidences)))]
        ev_paths = list(dict.fromkeys(ev.record.path for ev in output_evidences))
        detail = {"id": question.id, "answer": answer, "evidences": ev_paths, "scores": [(ev.record.path, ev.score, ev.reasons) for ev in evidences]}
        if trace:
            detail["dag"] = trace
        return Answer(question.id, answer, ev_paths), detail

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        for answer, detail in executor.map(answer_question, questions):
            answers.append(answer)
            details.append(detail)
            progress.update()
    progress.close()
    write_submission(questions_path, output, lake, answers)
    return {"questions": len(questions), "output": str(output), "details": details}
