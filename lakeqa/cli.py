from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .config import load_config
from .evaluation import evaluate_submission
from .indexing import build_index
from .pipeline import answer_batch
from .submission import validate_submission


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def _path(value: str) -> Path:
    return Path(value)


def _default_output() -> Path:
    return Path("results") / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f") / "submission.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lakeqa")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("--lake", type=_path, required=True)
    ingest.add_argument("--workdir", type=_path, default=Path(".lakeqa"))
    ingest.add_argument("--config", type=_path, default=DEFAULT_CONFIG)
    answer = commands.add_parser("answer")
    answer.add_argument("--questions", type=_path, required=True)
    answer.add_argument("--lake", type=_path, required=True)
    answer.add_argument("--workdir", type=_path, default=Path(".lakeqa"))
    answer.add_argument("--config", type=_path, default=DEFAULT_CONFIG)
    answer.add_argument("--output", type=_path)
    validate = commands.add_parser("validate")
    validate.add_argument("--questions", type=_path, required=True)
    validate.add_argument("--lake", type=_path, required=True)
    validate.add_argument("--submission", type=_path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--questions", type=_path, required=True)
    evaluate.add_argument("--submission", type=_path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    config = load_config(getattr(args, "config", None))
    try:
        if args.command == "ingest":
            result = build_index(args.lake, args.workdir, config)
        elif args.command == "answer":
            result = answer_batch(args.questions, args.lake, args.workdir, args.output or _default_output(), config)
        elif args.command == "validate":
            result = {"valid": True, "rows": len(validate_submission(args.questions, args.submission, args.lake))}
        elif args.command == "evaluate":
            result = evaluate_submission(args.questions, args.submission)
        else:
            raise AssertionError(args.command)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except Exception as exc:
        print(f"lakeqa: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
