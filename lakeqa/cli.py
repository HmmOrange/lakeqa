from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .answer.engine import answer_batch
from .answer.submission import SubmissionValidationError, validate_submission
from .contracts import RunConfig
from .evaluation import evaluate_submission
from .indexing.catalog import Catalog


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def _default_submission_path(now: datetime | None = None) -> Path:
    timestamp = (now or datetime.now().astimezone()).strftime("%Y%m%d-%H%M%S-%f")
    return Path("results") / timestamp / "submission.csv"


def _path(value: str) -> Path:
    return Path(value)


def _config(path: Path | None) -> RunConfig:
    return RunConfig.from_yaml(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lakeqa")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="Incrementally index a data lake")
    ingest.add_argument("--lake", type=_path, required=True)
    ingest.add_argument("--workdir", type=_path, default=Path(".lakeqa"))
    ingest.add_argument("--config", type=_path, default=DEFAULT_CONFIG)

    answer = commands.add_parser("answer", help="Answer a question CSV and write a validated submission")
    answer.add_argument("--questions", type=_path, required=True)
    answer.add_argument("--lake", type=_path, required=True)
    answer.add_argument("--workdir", type=_path, default=Path(".lakeqa"))
    answer.add_argument("--config", type=_path, default=DEFAULT_CONFIG)
    answer.add_argument(
        "--output",
        type=_path,
        help="Submission path (default: results/<datetime>/submission.csv)",
    )

    validate = commands.add_parser("validate", help="Strictly validate a submission")
    validate.add_argument("--questions", type=_path, required=True)
    validate.add_argument("--lake", type=_path, required=True)
    validate.add_argument("--submission", type=_path, required=True)

    evaluate = commands.add_parser("evaluate", help="Evaluate predictions against sample labels")
    evaluate.add_argument("--questions", type=_path, required=True)
    evaluate.add_argument("--submission", type=_path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "ingest":
            config = _config(args.config)
            with Catalog(args.workdir) as catalog:
                report = catalog.ingest(args.lake, config)
            print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
        elif args.command == "answer":
            output = args.output or _default_submission_path()
            report = answer_batch(
                args.questions, args.lake, args.workdir, output, _config(args.config)
            )
            print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        elif args.command == "validate":
            rows = validate_submission(args.questions, args.submission, args.lake)
            print(json.dumps({"valid": True, "rows": len(rows)}, indent=2))
        elif args.command == "evaluate":
            print(json.dumps(evaluate_submission(args.questions, args.submission), ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, SubmissionValidationError) as exc:
        print(f"lakeqa: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
