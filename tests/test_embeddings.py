import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lakeqa.indexing.embeddings import write_embeddings
from lakeqa.indexing.units import EvidenceUnit


class EmbeddingConcurrencyTest(TestCase):
    def test_embedding_batches_run_concurrently_and_are_written_in_order(self) -> None:
        lock = threading.Lock()
        workers_started = threading.Event()
        first_embedding_started = threading.Event()
        active = 0
        max_active = 0

        class FakeClient:
            last_error = ""

            def __init__(self, _config) -> None:
                pass

            @property
            def available(self) -> bool:
                return True

            def embed(self, texts, timeout=90):
                nonlocal active, max_active
                first_embedding_started.set()
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                    if active == 3:
                        workers_started.set()
                if not workers_started.wait(timeout=2):
                    raise AssertionError("Three embedding workers did not start")
                with lock:
                    active -= 1
                return [[float(text)] for text in texts]

        def units():
            for index in range(4):
                if index == 3 and not first_embedding_started.wait(timeout=2):
                    raise AssertionError("The unit stream was consumed before embedding started")
                yield EvidenceUnit(str(index), "data.txt", "text", str(index), {})

        config = {"retrieval": {"embedding_batch_size": 1, "embedding_concurrency": 3}}
        with TemporaryDirectory() as temp_dir:
            index_dir = Path(temp_dir)
            with patch("lakeqa.indexing.embeddings.EmbeddingClient", FakeClient):
                written = write_embeddings(units(), index_dir, config, total_units=4)
            rows = [json.loads(line) for line in (index_dir / "embeddings.jsonl").read_text().splitlines()]

        self.assertEqual(written, 4)
        self.assertEqual(max_active, 3)
        self.assertEqual([row["unit_id"] for row in rows], ["0", "1", "2", "3"])
