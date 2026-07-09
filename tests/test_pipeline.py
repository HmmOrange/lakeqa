import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lakeqa.models import Evidence, FileRecord, Question
from lakeqa.pipeline import answer_batch


class PipelineConcurrencyTest(TestCase):
    def test_answers_five_questions_concurrently_and_preserves_order(self) -> None:
        questions = [Question(str(index), f"question {index}", index) for index in range(7)]
        lock = threading.Lock()
        five_workers_started = threading.Event()
        active = 0
        max_active = 0

        def retrieve(question, _records, _workdir, *, top_k, config):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                if active == 5:
                    five_workers_started.set()
            if not five_workers_started.wait(timeout=2):
                raise AssertionError("Five retrieval workers did not start")
            with lock:
                active -= 1
            record = FileRecord(f"{question}.txt", Path(f"{question}.txt"), "document", "text/plain", 0)
            return [Evidence(record, 1.0, ("test",))]

        written_answers = []
        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.pipeline.load_index", return_value=[]),
            patch("lakeqa.pipeline.read_questions", return_value=questions),
            patch("lakeqa.pipeline.retrieve", side_effect=retrieve),
            patch("lakeqa.pipeline.solve", side_effect=lambda question, *_args: question),
            patch("lakeqa.pipeline.write_submission", side_effect=lambda *_args: written_answers.extend(_args[-1])),
        ):
            result = answer_batch(
                Path("questions.csv"),
                Path("lake"),
                Path(temp_dir),
                Path(temp_dir) / "submission.csv",
                {"decomposition": {"enabled": False}},
            )

        self.assertEqual(max_active, 5)
        self.assertEqual([answer.id for answer in written_answers], [question.id for question in questions])
        self.assertEqual([detail["id"] for detail in result["details"]], [question.id for question in questions])

    def test_writes_retrieval_audit_next_to_submission(self) -> None:
        questions = [Question("q1", "Where is the answer?", 0)]

        def retrieve(question, _records, _workdir, *, top_k, config):
            record = FileRecord("answer.txt", Path("answer.txt"), "document", "text/plain", 0)
            return [Evidence(record, 12.5, ("tfidf", "source"))]

        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.pipeline.load_index", return_value=[]),
            patch("lakeqa.pipeline.read_questions", return_value=questions),
            patch("lakeqa.pipeline.retrieve", side_effect=retrieve),
            patch("lakeqa.pipeline.solve", return_value="42"),
            patch("lakeqa.pipeline.write_submission"),
        ):
            output = Path(temp_dir) / "run" / "submission.csv"
            answer_batch(
                Path("questions.csv"),
                Path("lake"),
                Path(temp_dir),
                output,
                {"decomposition": {"enabled": False}},
            )
            audit_json = output.parent / "retrieval_audit.json"
            audit_md = output.parent / "retrieval_audit.md"

            self.assertTrue(audit_json.exists())
            self.assertTrue(audit_md.exists())
            payload = json.loads(audit_json.read_text(encoding="utf-8"))

        self.assertEqual(payload[0]["question"], "Where is the answer?")
        self.assertEqual(payload[0]["attempts"][0]["top_retrieved"][0]["path"], "answer.txt")
