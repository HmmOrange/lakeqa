from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # Keep the runner usable before dependencies are installed.
    tqdm = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = PROJECT_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _quote_command(command: list[str]) -> str:
    return " ".join(f'"{item}"' if " " in item else item for item in command)


def _json_from_stdout(stdout: str) -> object | None:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        return json.loads(stdout[start : end + 1])
    except json.JSONDecodeError:
        return None


def _format_duration(seconds: float) -> str:
    minutes, remainder = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours}h {minutes}m {remainder:.1f}s"
    if minutes:
        return f"{minutes}m {remainder:.1f}s"
    return f"{remainder:.1f}s"


def _stage_progress(total: int):
    if tqdm is None:
        return None
    return tqdm(total=total, desc="LakeQA pipeline", unit="step", dynamic_ncols=True)


def _advance(progress, label: str) -> None:
    if progress is None:
        return
    progress.set_postfix_str(label)
    progress.update(1)


def _print(message: str, *, error: bool = False) -> None:
    if tqdm is not None:
        tqdm.write(message, file=sys.stderr if error else sys.stdout)
    else:
        print(message, file=sys.stderr if error else sys.stdout, flush=True)


def _reader_thread(pipe, stream, chunks: list[str]) -> threading.Thread:
    def read() -> None:
        while True:
            chunk = pipe.read(1)
            if not chunk:
                break
            chunks.append(chunk)
            stream.write(chunk)
            stream.flush()

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    return thread


def run_command(
    name: str,
    command: list[str],
    *,
    log_path: Path | None = None,
    json_path: Path | None = None,
) -> object | None:
    _print(f"\n==> {name}")
    command_text = _quote_command(command)
    _print(command_text)
    started_at = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    stdout_thread = _reader_thread(process.stdout, sys.stdout, stdout_chunks) if process.stdout else None
    stderr_thread = _reader_thread(process.stderr, sys.stderr, stderr_chunks) if process.stderr else None
    returncode = process.wait()
    if stdout_thread:
        stdout_thread.join()
    if stderr_thread:
        stderr_thread.join()
    elapsed = time.perf_counter() - started_at
    _print(f"{name} finished in {_format_duration(elapsed)}")
    stdout = "".join(stdout_chunks)
    stderr = "".join(stderr_chunks)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "\n".join(
                [
                    f"step: {name}",
                    f"command: {command_text}",
                    f"returncode: {returncode}",
                    f"elapsed_seconds: {elapsed:.3f}",
                    "",
                    "stdout:",
                    stdout,
                    "",
                    "stderr:",
                    stderr,
                ]
            ),
            encoding="utf-8",
        )
    parsed = _json_from_stdout(stdout)
    if json_path and parsed is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    if returncode != 0:
        raise SystemExit(f"{name} failed with exit code {returncode}")
    return parsed


def run_step(name: str, arguments: list[str], *, artifact_stem: str, run_dir: Path) -> object | None:
    return run_command(
        name,
        [str(VENV_PYTHON), "-m", "lakeqa", *arguments],
        log_path=run_dir / f"{artifact_stem}.log",
        json_path=run_dir / f"{artifact_stem}.json",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the complete LakeQA sample pipeline.")
    parser.add_argument("--lake", default="Data-Lake")
    parser.add_argument("--questions", default="0.Sample_Data - Sample Data.csv")
    parser.add_argument("--workdir", default=".lakeqa")
    parser.add_argument("--config", default="lakeqa/config.yaml")
    parser.add_argument("--output")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--run-dir")
    parser.add_argument("--no-root-copy", action="store_true")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-evaluate", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    return parser


def main() -> None:
    started_at = time.perf_counter()
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else Path(args.results_dir) / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = run_dir if run_dir.is_absolute() else PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output) if args.output else run_dir / "submission.csv"
    output_path = output_path if output_path.is_absolute() else PROJECT_ROOT / output_path
    root_submission = PROJECT_ROOT / "submission.csv"

    manifest: dict[str, object] = {
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT) if run_dir.is_relative_to(PROJECT_ROOT) else run_dir),
        "submission": str(output_path.relative_to(PROJECT_ROOT) if output_path.is_relative_to(PROJECT_ROOT) else output_path),
        "root_submission": str(root_submission.relative_to(PROJECT_ROOT)),
        "lake": args.lake,
        "questions": args.questions,
        "workdir": args.workdir,
        "config": args.config,
        "started_at": datetime.now().astimezone().isoformat(),
        "steps": [],
    }
    total_steps = (
        (0 if VENV_PYTHON.exists() else 1)
        + (0 if args.skip_install else 1)
        + (0 if args.skip_ingest else 1)
        + 2
        + (0 if args.skip_evaluate else 1)
    )
    progress = _stage_progress(total_steps)

    try:
        if not VENV_PYTHON.exists():
            run_command(
                "Creating virtual environment",
                [sys.executable, "-m", "venv", str(VENV_DIR)],
                log_path=run_dir / "venv.log",
            )
            _advance(progress, "venv")
        if not args.skip_install:
            run_command(
                "Installing LakeQA",
                [str(VENV_PYTHON), "-m", "pip", "install", "-e", "."],
                log_path=run_dir / "install.log",
            )
            _advance(progress, "install")

        if not args.skip_ingest:
            run_step(
                "Indexing data lake",
                ["ingest", "--lake", args.lake, "--workdir", args.workdir, "--config", args.config],
                artifact_stem="ingest",
                run_dir=run_dir,
            )
            manifest["steps"].append("ingest")
            _advance(progress, "ingest")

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
                str(output_path),
            ],
            artifact_stem="answer",
            run_dir=run_dir,
        )
        manifest["steps"].append("answer")
        if not args.no_root_copy and output_path.resolve() != root_submission.resolve():
            shutil.copy2(output_path, root_submission)
            manifest["root_submission_copied"] = True
        _advance(progress, "answer")

        run_step(
            "Validating submission",
            [
                "validate",
                "--questions",
                args.questions,
                "--lake",
                args.lake,
                "--submission",
                str(output_path),
            ],
            artifact_stem="validate",
            run_dir=run_dir,
        )
        manifest["steps"].append("validate")
        _advance(progress, "validate")

        if not args.skip_evaluate:
            run_step(
                "Evaluating sample submission",
                ["evaluate", "--questions", args.questions, "--submission", str(output_path)],
                artifact_stem="evaluate",
                run_dir=run_dir,
            )
            manifest["steps"].append("evaluate")
            _advance(progress, "evaluate")
    finally:
        if progress is not None:
            progress.close()

    manifest["completed_at"] = datetime.now().astimezone().isoformat()
    manifest["elapsed_seconds"] = round(time.perf_counter() - started_at, 3)
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull run completed: {output_path}")
    print(f"Artifacts saved in: {run_dir}")
    print(f"Total time: {_format_duration(manifest['elapsed_seconds'])}")


if __name__ == "__main__":
    main()
