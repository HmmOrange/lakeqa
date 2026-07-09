from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lakeqa.models import Evidence, FileRecord
from lakeqa.solvers.documents import build_context
from lakeqa.solvers.tools import SolverTool, solve_with_tools


class SolverRoutingTest(TestCase):
    def test_solves_from_full_original_file_and_skips_paraphrased_abstention(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            extracted = workdir / "index" / "text" / "full.txt"
            extracted.parent.mkdir(parents=True)
            extracted.write_text("beginning\nthe decisive fact is forty two\nending", encoding="utf-8")
            record = FileRecord(
                "arbitrary/source.pdf",
                workdir / "source.pdf",
                "document",
                "application/pdf",
                100,
                "index/text/full.txt",
            )
            chunks = [
                Evidence(record, 2.0, ("embedding",), "chunk-1", "beginning"),
                Evidence(record, 1.0, ("tfidf",), "chunk-2", "ending"),
            ]
            evidence_counts: list[int] = []
            contexts: list[str] = []

            def abstaining_tool(_question, evidences, _categories, _workdir, _config):
                evidence_counts.append(len(evidences))
                return "I couldn’t find that information in the provided document."

            def answering_tool(_question, evidences, _categories, _workdir, _config):
                evidence_counts.append(len(evidences))
                contexts.append(build_context(_question, evidences, _workdir, 1_000))
                return "forty two"

            tools = [
                SolverTool("first", lambda _categories: True, abstaining_tool),
                SolverTool("second", lambda _categories: True, answering_tool),
            ]
            with patch("lakeqa.solvers.tools.solver_tools", return_value=tools):
                answer = solve_with_tools("What is the decisive fact?", chunks, workdir, {})

        self.assertEqual(answer, "forty two")
        self.assertEqual(evidence_counts, [1, 1])
        self.assertIn("the decisive fact is forty two", contexts[0])

    def test_skips_unplanned_expensive_structured_fallback(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            table = workdir / "data.xlsx"
            table.write_bytes(b"placeholder")
            record = FileRecord("data.xlsx", table, "table", ".xlsx", table.stat().st_size)
            evidences = [Evidence(record, 1.0, ("test",), "unit", "The answer is forty two.")]
            calls: list[str] = []

            def context_tool(_question, _evidences, _categories, _workdir, _config):
                calls.append("context_rag")
                return None

            def table_tool(_question, _evidences, _categories, _workdir, _config):
                calls.append("table_query")
                raise AssertionError("Unplanned table fallback should not run")

            tools = [
                SolverTool("context_rag", lambda _categories: True, context_tool),
                SolverTool("table_query", lambda _categories: True, table_tool),
            ]
            with patch("lakeqa.solvers.tools.solver_tools", return_value=tools):
                answer = solve_with_tools("What is the answer?", evidences, workdir, {})

        self.assertIsNone(answer)
        self.assertEqual(calls, ["context_rag"])

    def test_runs_planned_structured_tool(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            table = workdir / "Credit.csv"
            table.write_text("Limit,Balance\n1,2\n", encoding="utf-8")
            record = FileRecord("Credit.csv", table, "table", ".csv", table.stat().st_size)
            evidences = [Evidence(record, 1.0, ("test",), "unit", "Limit Balance")]
            calls: list[str] = []

            def table_tool(_question, _evidences, _categories, _workdir, _config):
                calls.append("table_query")
                return "0.86"

            tools = [
                SolverTool("context_rag", lambda _categories: True, lambda *_args: None),
                SolverTool("table_query", lambda _categories: True, table_tool),
            ]
            with patch("lakeqa.solvers.tools.solver_tools", return_value=tools):
                answer = solve_with_tools(
                    'Determine the correlation coefficient between "Limit" and "Balance" columns in Credit.csv.',
                    evidences,
                    workdir,
                    {},
                )

        self.assertEqual(answer, "0.86")
        self.assertEqual(calls, ["table_query"])
