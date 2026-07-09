from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lakeqa.iterative import answer_iteratively
from lakeqa.iterative import _retry_query
from lakeqa.models import Evidence, FileRecord
from lakeqa.support import SupportDecision


def _evidence(path: str, content: str) -> Evidence:
    record = FileRecord(path, Path(path), "document", "text/plain", len(content))
    return Evidence(record, 1.0, ("test",), path, content)


class IterativeAnsweringTest(TestCase):
    def test_answers_on_first_supported_retrieval(self) -> None:
        evidence = _evidence("answer.txt", "answer is 42")

        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.iterative.retrieve", return_value=[evidence]) as retrieve,
            patch(
                "lakeqa.iterative.judge_support",
                return_value=SupportDecision(True, "42", ["E0"]),
            ),
        ):
            answer, evidences, trace = answer_iteratively(
                "What is the answer?",
                [],
                Path(temp_dir),
                {"answering": {"max_retrieval_attempts": 3}},
            )

        self.assertEqual(answer, "42")
        self.assertEqual(evidences, [evidence])
        self.assertEqual(retrieve.call_count, 1)
        self.assertEqual(trace["mode"], "iterative")
        self.assertTrue(trace["final_support"]["supported"])

    def test_retries_when_support_reports_missing_information(self) -> None:
        first = _evidence("wrong.txt", "not it")
        second = _evidence("right.txt", "answer is 42")

        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.iterative.retrieve", side_effect=[[first], [second]]) as retrieve,
            patch(
                "lakeqa.iterative.judge_support",
                side_effect=[
                    SupportDecision(False, missing_information="answer document", retry_query="answer document"),
                    SupportDecision(True, "42", ["E1"]),
                ],
            ),
        ):
            answer, evidences, trace = answer_iteratively(
                "What is the answer?",
                [],
                Path(temp_dir),
                {"answering": {"max_retrieval_attempts": 3}},
            )

        self.assertEqual(answer, "42")
        self.assertEqual(evidences, [second])
        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(len(trace["attempts"]), 2)

    def test_retry_query_preserves_original_question_and_source_anchors(self) -> None:
        query = _retry_query(
            'What is the average "Grade" in class_grades.sql?',
            {
                "quoted_terms": ["Grade"],
                "path_hints": ["class_grades.sql"],
                "key_terms": ["average"],
            },
            SupportDecision(False, missing_information="SQL rows with grades", retry_query="Please provide the answer table."),
        )

        self.assertIn('Original question:\nWhat is the average "Grade" in class_grades.sql?', query)
        self.assertIn("quoted terms: Grade", query)
        self.assertIn("path hints: class_grades.sql", query)
        self.assertIn("Missing information:\nSQL rows with grades", query)
        self.assertIn("answer table", query)

    def test_retry_query_does_not_become_retry_hint_only(self) -> None:
        query = _retry_query(
            "Use Credit.csv to compare Limit and Balance.",
            {"path_hints": ["Credit.csv"], "key_terms": ["Limit", "Balance"]},
            SupportDecision(False, retry_query="Balance values"),
        )

        self.assertIn("Use Credit.csv to compare Limit and Balance.", query)
        self.assertIn("Credit.csv", query)
        self.assertIn("Balance values", query)

    def test_abstains_after_max_attempts(self) -> None:
        evidence = _evidence("wrong.txt", "not it")

        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.iterative.retrieve", return_value=[evidence]),
            patch(
                "lakeqa.iterative.judge_support",
                return_value=SupportDecision(False, missing_information="missing"),
            ),
        ):
            answer, evidences, trace = answer_iteratively(
                "What is the answer?",
                [],
                Path(temp_dir),
                {"answering": {"max_retrieval_attempts": 2}},
            )

        self.assertEqual(answer, "Not enough data to answer.")
        self.assertEqual(evidences, [])
        self.assertFalse(trace["final_support"]["supported"])

    def test_rejects_supported_answer_without_support_ids(self) -> None:
        evidence = _evidence("answer.txt", "answer is 42")

        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.iterative.retrieve", return_value=[evidence]),
            patch(
                "lakeqa.iterative.judge_support",
                return_value=SupportDecision(False, "42", []),
            ),
        ):
            answer, evidences, _trace = answer_iteratively(
                "What is the answer?",
                [],
                Path(temp_dir),
                {"answering": {"max_retrieval_attempts": 1}},
            )

        self.assertEqual(answer, "Not enough data to answer.")
        self.assertEqual(evidences, [])

    def test_preserves_multiple_choice_format_repair(self) -> None:
        evidence = _evidence("grades.txt", "The correct value is 7.55.")
        question = "Pick the answer\nA. 7.45\nB. 7.50\nC. 7.55\nD. 7.60"

        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.iterative.retrieve", return_value=[evidence]),
            patch(
                "lakeqa.iterative.judge_support",
                return_value=SupportDecision(True, "7.55", ["E0"]),
            ),
        ):
            answer, _evidences, _trace = answer_iteratively(
                question,
                [],
                Path(temp_dir),
                {"answering": {"max_retrieval_attempts": 1}},
            )

        self.assertEqual(answer, "C")

    def test_accepts_computed_observation_answer_for_explicit_collection(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            text_dir = root / "index" / "text"
            text_dir.mkdir(parents=True)
            one_text = text_dir / "one.txt"
            many_text = text_dir / "many.txt"
            one_text.write_text("A single visible number 7.", encoding="utf-8")
            many_text.write_text("Visible numbers 1 2 3.", encoding="utf-8")
            one = root / "one.png"
            many = root / "many.png"
            one.write_bytes(b"image")
            many.write_bytes(b"image")
            evidences = [
                Evidence(
                    FileRecord("digits/one.png", one, "image", ".png", one.stat().st_size, "index/text/one.txt"),
                    1.0,
                    ("explicit-collection",),
                ),
                Evidence(
                    FileRecord("digits/many.png", many, "image", ".png", many.stat().st_size, "index/text/many.txt"),
                    1.0,
                    ("explicit-collection",),
                ),
            ]

            with (
                patch("lakeqa.iterative.retrieve", return_value=evidences),
                patch("lakeqa.iterative.solve", return_value="1"),
                patch("lakeqa.iterative.judge_support", return_value=SupportDecision(False, missing_information="computed")),
            ):
                answer, selected, _trace = answer_iteratively(
                    'How many images in "digits" contain exactly one digit?',
                    [evidence.record for evidence in evidences],
                    root,
                    {"answering": {"max_retrieval_attempts": 1}},
                )

        self.assertEqual(answer, "1")
        self.assertEqual([e.record.path for e in selected], ["digits/one.png", "digits/many.png"])

    def test_accepts_computed_numeric_answer_for_explicit_table(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            table = root / "Credit.csv"
            table.write_text("A,B\n1,2\n2,4\n3,6\n", encoding="utf-8")
            record = FileRecord("tables/Credit.csv", table, "table", ".csv", table.stat().st_size)
            evidence = Evidence(record, 1.0, ("test",), "unit", "A B")
            question = 'Determine the correlation coefficient between "A" and "B" columns in Credit.csv, rounded to two decimal places.'

            with (
                patch("lakeqa.iterative.retrieve", return_value=[evidence]),
                patch("lakeqa.iterative.solve", return_value="1.00"),
                patch("lakeqa.iterative.judge_support", return_value=SupportDecision(False, missing_information="computed")),
            ):
                answer, selected, _trace = answer_iteratively(
                    question,
                    [record],
                    root,
                    {"answering": {"max_retrieval_attempts": 1}},
                )

        self.assertEqual(answer, "1.00")
        self.assertEqual(selected, [evidence])

    def test_rejects_computed_table_answer_without_explicit_scope(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_path = root / "cities_a.csv"
            second_path = root / "cities_b.csv"
            first_path.write_text("city,population\nA,94\n", encoding="utf-8")
            second_path.write_text("city,population\nB,12\n", encoding="utf-8")
            records = [
                FileRecord("cities_a.csv", first_path, "table", ".csv", first_path.stat().st_size),
                FileRecord("cities_b.csv", second_path, "table", ".csv", second_path.stat().st_size),
            ]
            evidences = [
                Evidence(records[0], 1.0, ("test",), "a", "population"),
                Evidence(records[1], 1.0, ("test",), "b", "population"),
            ]
            with (
                patch("lakeqa.iterative.retrieve", return_value=evidences),
                patch("lakeqa.iterative.solve", return_value="94"),
                patch("lakeqa.iterative.judge_support", return_value=SupportDecision(False, missing_information="unsupported")),
            ):
                answer, evidences, _trace = answer_iteratively(
                    "What city in both hemispheres has the highest population?",
                    records,
                    root,
                    {"answering": {"max_retrieval_attempts": 1}},
                )

        self.assertEqual(answer, "Not enough data to answer.")
        self.assertEqual(evidences, [])
