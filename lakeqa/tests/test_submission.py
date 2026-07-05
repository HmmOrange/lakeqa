from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from lakeqa.contracts import AnswerRecord
from lakeqa.answer.submission import SubmissionValidationError, validate_submission, write_submission_atomic


class SubmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lake = self.root / "lake"
        self.lake.mkdir()
        (self.lake / "x.txt").write_text("source", encoding="utf-8")
        self.questions = self.root / "questions.csv"
        with self.questions.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["STT", "Question", "Groundtruth"])
            writer.writerow(["001", "What?", "secret"])
            writer.writerow(["A-2", "Explain", "secret"])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_atomic_round_trip_preserves_ids_and_json(self) -> None:
        output = self.root / "submission.csv"
        expected = [
            AnswerRecord("001", 'A "quoted" answer', ["x.txt"]),
            AnswerRecord("A-2", "Second", []),
        ]
        write_submission_atomic(self.questions, output, self.lake, expected)
        actual = validate_submission(self.questions, output, self.lake)
        self.assertEqual(
            [(item.id, item.answer, item.evidences) for item in actual],
            [(item.id, item.answer, item.evidences) for item in expected],
        )
        self.assertFalse(output.read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_rejects_python_repr_and_backslashes(self) -> None:
        output = self.root / "bad.csv"
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "answer", "evidences"])
            writer.writerow(["001", "ok", "['x.txt']"])
            writer.writerow(["A-2", "ok", json.dumps([])])
        with self.assertRaises(SubmissionValidationError):
            validate_submission(self.questions, output, self.lake)

        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "answer", "evidences"])
            writer.writerow(["001", "ok", json.dumps(["folder\\x.txt"])])
            writer.writerow(["A-2", "ok", json.dumps([])])
        with self.assertRaises(SubmissionValidationError):
            validate_submission(self.questions, output, self.lake)

    def test_rejects_wrong_order_null_and_internal_error(self) -> None:
        for rows in (
            [("A-2", "ok", []), ("001", "ok", [])],
            [("001", "None", []), ("A-2", "ok", [])],
            [("001", "internal error: failed", []), ("A-2", "ok", [])],
        ):
            output = self.root / "bad.csv"
            with output.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "answer", "evidences"])
                for row_id, answer, evidence in rows:
                    writer.writerow([row_id, answer, json.dumps(evidence)])
            with self.assertRaises(SubmissionValidationError):
                validate_submission(self.questions, output, self.lake)

    def test_rejects_bom_absolute_missing_and_multiline(self) -> None:
        output = self.root / "bad.csv"
        cases = [
            [("001", "ok", ["C:/secret.txt"]), ("A-2", "ok", [])],
            [("001", "ok", ["missing*.txt"]), ("A-2", "ok", [])],
            [("001", "line one\nline two", []), ("A-2", "ok", [])],
        ]
        for rows in cases:
            with output.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "answer", "evidences"])
                for row_id, answer, evidence in rows:
                    writer.writerow([row_id, answer, json.dumps(evidence)])
            with self.assertRaises(SubmissionValidationError):
                validate_submission(self.questions, output, self.lake)

        output.write_bytes(b"\xef\xbb\xbfid,answer,evidences\n001,ok,[]\nA-2,ok,[]\n")
        with self.assertRaises(SubmissionValidationError):
            validate_submission(self.questions, output, self.lake)

    def test_valid_collection_glob(self) -> None:
        folder = self.lake / "images"
        folder.mkdir()
        (folder / "one.png").write_bytes(b"not-an-image-but-an-existing-source")
        output = self.root / "submission.csv"
        write_submission_atomic(
            self.questions,
            output,
            self.lake,
            [AnswerRecord("001", "1", ["images/*"]), AnswerRecord("A-2", "ok", [])],
        )
        self.assertEqual(validate_submission(self.questions, output, self.lake)[0].evidences, ["images/*"])


if __name__ == "__main__":
    unittest.main()
