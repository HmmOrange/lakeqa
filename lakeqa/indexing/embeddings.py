from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Iterator, Sized
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from typing import Any

import requests

from ..progress import ProgressBar
from .units import EvidenceUnit


class EmbeddingClient:
    def __init__(self, config: dict[str, Any]) -> None:
        models = config.get("models", {})
        self.settings = models.get("embedding", {}) if isinstance(models, dict) else {}
        self.last_error = ""

    @property
    def available(self) -> bool:
        return bool(self.settings.get("base_url") and (self.settings.get("id") or self.settings.get("model")))

    def embed(self, texts: list[str], timeout: int = 90) -> list[list[float]] | None:
        self.last_error = ""
        if not texts or not self.available:
            self.last_error = "embedding model is not configured"
            return None
        base_url = str(self.settings["base_url"]).rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.settings.get("api_key"):
            headers["Authorization"] = f"Bearer {self.settings['api_key']}"
        payload = {"model": self.settings.get("id") or self.settings.get("model"), "input": texts}
        try:
            response = requests.post(f"{base_url}/embeddings", headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()["data"]
            return [item["embedding"] for item in sorted(data, key=lambda item: item.get("index", 0))]
        except Exception as exc:
            response = getattr(exc, "response", None)
            if response is not None:
                self.last_error = f"{response.status_code}: {response.text[:300]}"
            else:
                self.last_error = str(exc)
            return None


def write_embeddings(
    units: Iterable[EvidenceUnit],
    index_dir: Path,
    config: dict[str, Any],
    batch_size: int = 32,
    total_units: int | None = None,
) -> int:
    client = EmbeddingClient(config)
    if not client.available:
        (index_dir / "embedding_errors.jsonl").write_text(
            json.dumps({"error": "embedding model is not configured"}) + "\n",
            encoding="utf-8",
        )
        return 0
    retrieval_config = config.get("retrieval", {})
    max_chars = int(retrieval_config.get("embedding_max_chars", 2000))
    batch_size = max(1, int(retrieval_config.get("embedding_batch_size", batch_size)))
    indexing_config = config.get("indexing", {})
    concurrency = max(
        1,
        int(
            retrieval_config.get(
                "embedding_concurrency",
                indexing_config.get("concurrency", config.get("concurrency", 5)),
            )
        ),
    )
    if total_units is None and isinstance(units, Sized):
        total_units = len(units)
    written = 0
    out = index_dir / "embeddings.jsonl"
    error_path = index_dir / "embedding_errors.jsonl"
    progress = ProgressBar("Embedding units", total_units or 0, enabled=total_units is not None)
    try:
        with out.open("w", encoding="utf-8") as handle:
            with error_path.open("w", encoding="utf-8") as errors:
                batches = _batches(units, batch_size)
                if concurrency == 1:
                    rendered = ((_render_batch(config, batch, max_chars), len(batch)) for batch in batches)
                    for result, processed in rendered:
                        written += _write_rendered(result, handle, errors)
                        progress.set_status(f"written: {written}")
                        progress.update(processed)
                else:
                    with ThreadPoolExecutor(max_workers=concurrency) as executor:
                        pending: deque[tuple[Any, int]] = deque()
                        for _ in range(concurrency):
                            batch = next(batches, None)
                            if batch is None:
                                break
                            pending.append((executor.submit(_render_batch, config, batch, max_chars), len(batch)))
                        while pending:
                            future, processed = pending.popleft()
                            written += _write_rendered(future.result(), handle, errors)
                            progress.set_status(f"written: {written}")
                            progress.update(processed)
                            batch = next(batches, None)
                            if batch is not None:
                                pending.append((executor.submit(_render_batch, config, batch, max_chars), len(batch)))
    finally:
        progress.close()
    if written == 0:
        out.unlink(missing_ok=True)
    if error_path.exists() and error_path.stat().st_size == 0:
        error_path.unlink()
    return written


def _batches(units: Iterable[EvidenceUnit], batch_size: int) -> Iterator[list[EvidenceUnit]]:
    batch: list[EvidenceUnit] = []
    for unit in units:
        batch.append(unit)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _write_rendered(result: tuple[int, str, str], handle: Any, errors: Any) -> int:
    count, output, failures = result
    handle.write(output)
    errors.write(failures)
    return count


def _render_batch(
    config: dict[str, Any],
    units: list[EvidenceUnit],
    max_chars: int,
) -> tuple[int, str, str]:
    output = StringIO()
    errors = StringIO()
    count = _write_batch(EmbeddingClient(config), output, errors, units, max_chars)
    return count, output.getvalue(), errors.getvalue()


def _write_batch(
    client: EmbeddingClient,
    handle: Any,
    errors: Any,
    units: list[EvidenceUnit],
    max_chars: int,
) -> int:
    embeddings = client.embed([unit.content[:max_chars] for unit in units])
    if embeddings and len(embeddings) == len(units):
        for unit, embedding in zip(units, embeddings, strict=True):
            handle.write(json.dumps({"unit_id": unit.id, "path": unit.path, "embedding": embedding}) + "\n")
        return len(units)
    if len(units) > 1:
        midpoint = len(units) // 2
        return _write_batch(client, handle, errors, units[:midpoint], max_chars) + _write_batch(
            client, handle, errors, units[midpoint:], max_chars
        )
    unit = units[0]
    errors.write(json.dumps({"unit_id": unit.id, "path": unit.path, "error": client.last_error}) + "\n")
    return 0


def load_embeddings(index_dir: Path) -> dict[str, list[float]]:
    path = index_dir / "embeddings.jsonl"
    if not path.exists():
        return {}
    embeddings: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            embeddings[item["unit_id"]] = item["embedding"]
    return embeddings
