from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def unique_paths(items: list[dict]) -> list[str]:
    paths: list[str] = []
    for item in items:
        path = item["path"]
        if path not in paths:
            paths.append(path)
    return paths


def main() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 3:
        raise SystemExit("usage: inspect_dag_details.py QUESTIONS_CSV DETAILS_JSON [ID ...]")
    questions_path = Path(sys.argv[1])
    details_path = Path(sys.argv[2])
    keep_ids = set(sys.argv[3:])
    with questions_path.open("r", encoding="utf-8-sig", newline="") as handle:
        questions = {row["STT"]: row for row in csv.DictReader(handle)}
    details = json.loads(details_path.read_text(encoding="utf-8"))

    summary = []
    for item in details["details"]:
        if keep_ids and item["id"] not in keep_ids:
            continue
        dag = item.get("dag", {})
        nodes = []
        for node in dag.get("nodes", []):
            nodes.append(
                {
                    "id": node["id"],
                    "question": node["question"],
                    "answer": node["answer"],
                    "queries": node.get("retrieval_queries", []),
                    "retrieved": unique_paths(node.get("retrieved_evidences", []))[:10],
                    "selected": unique_paths(node.get("evidences", []))[:10],
                }
            )
        fallback = dag.get("fallback")
        if fallback:
            fallback = {
                "answer": fallback.get("answer"),
                "retrieved": unique_paths(fallback.get("retrieved_evidences", []))[:10],
                "selected": unique_paths(fallback.get("evidences", []))[:10],
            }
        summary.append(
            {
                "id": item["id"],
                "question": questions[item["id"]]["Question"],
                "groundtruth": questions[item["id"]].get("Groundtruth"),
                "final": item["answer"],
                "decomposition_source": dag.get("decomposition_source"),
                "nodes": nodes,
                "fallback": fallback,
            }
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
