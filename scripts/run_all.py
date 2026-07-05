from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = PROJECT_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def run_command(name: str, command: list[str]) -> None:
    print(f"\n==> {name}", flush=True)
    print(" ".join(f'"{item}"' if " " in item else item for item in command), flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"{name} failed with exit code {completed.returncode}")


def run_step(name: str, arguments: list[str]) -> None:
    run_command(name, [str(VENV_PYTHON), "-m", "lakeqa", *arguments])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the complete LakeQA sample pipeline.")
    parser.add_argument("--lake", default="Data-Lake")
    parser.add_argument("--questions", default="0.Sample_Data - Sample Data.csv")
    parser.add_argument("--workdir", default=".lakeqa")
    parser.add_argument("--config", default="lakeqa/config.yaml")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-evaluate", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if not VENV_PYTHON.exists():
        run_command(
            "Creating virtual environment",
            [sys.executable, "-m", "venv", str(VENV_DIR)],
        )
    if not args.skip_install:
        run_command(
            "Installing LakeQA",
            [str(VENV_PYTHON), "-m", "pip", "install", "-e", "."],
        )

    if not args.skip_ingest:
        run_step(
            "Indexing data lake",
            ["ingest", "--lake", args.lake, "--workdir", args.workdir, "--config", args.config],
        )

    run_step(
        "Answering questions",
        [
            "answer",
            "--questions",
            args.questions,
            "--lake",
            args.lake,
            "--workdir",
            args.workdir,
            "--config",
            args.config,
            "--output",
            args.output,
        ],
    )
    run_step(
        "Validating submission",
        [
            "validate",
            "--questions",
            args.questions,
            "--lake",
            args.lake,
            "--submission",
            args.output,
        ],
    )

    if not args.skip_evaluate:
        run_step(
            "Evaluating sample submission",
            ["evaluate", "--questions", args.questions, "--submission", args.output],
        )

    print(f"\nFull run completed: {args.output}")


if __name__ == "__main__":
    main()
