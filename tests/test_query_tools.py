from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import openpyxl

from lakeqa.models import Evidence, FileRecord
from lakeqa.query_tools.observations import solve_observation_query
from lakeqa.query_tools.router import plan_query
from lakeqa.query_tools.structure import solve_structure_query
from lakeqa.solvers.tools import solve_with_tools


DETERMINISTIC_CONFIG = {"solvers": {"deterministic_structured": True}}


class QueryToolsTest(TestCase):
    def test_inventory_counts_files_by_scope_and_extension(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            png = root / "assets" / "a.png"
            jpg = root / "assets" / "b.jpg"
            txt = root / "docs" / "c.txt"
            png.parent.mkdir()
            txt.parent.mkdir()
            png.write_bytes(b"png")
            jpg.write_bytes(b"jpg")
            txt.write_text("hello", encoding="utf-8")
            evidences = [
                Evidence(FileRecord("assets/a.png", png, "image", ".png", png.stat().st_size), 1, ()),
                Evidence(FileRecord("assets/b.jpg", jpg, "image", ".jpg", jpg.stat().st_size), 1, ()),
                Evidence(FileRecord("docs/c.txt", txt, "document", ".txt", txt.stat().st_size), 1, ()),
            ]

            answer = solve_with_tools('How many .png files are in "assets"?', evidences, root, {})

        self.assertEqual(answer, "1")

    def test_inventory_does_not_count_source_modality_mentions(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            audio = root / "meeting.m4a"
            audio.write_bytes(b"audio")
            evidences = [
                Evidence(FileRecord("meeting.m4a", audio, "audio", ".m4a", audio.stat().st_size), 1, ()),
            ]

            answer = solve_with_tools(
                "Based on the audio meeting summary, what was the total number of participants?",
                evidences,
                root,
                {},
            )

        self.assertIsNone(answer)

    def test_content_counts_characters_from_extracted_text(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            text_path = root / "index" / "text" / "doc.txt"
            text_path.parent.mkdir(parents=True)
            text_path.write_text("abcdef", encoding="utf-8")
            source = root / "doc.pdf"
            source.write_bytes(b"pdf")
            record = FileRecord("docs/doc.pdf", source, "document", ".pdf", 3, "index/text/doc.txt")
            evidences = [Evidence(record, 1, ())]

            answer = solve_with_tools("How many characters are in the document?", evidences, root, {})

        self.assertEqual(answer, "6")

    def test_structure_counts_csv_rows(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            table = root / "data.csv"
            table.write_text("name,value\nA,1\nB,2\n", encoding="utf-8")
            evidences = [
                Evidence(FileRecord("data.csv", table, "table", ".csv", table.stat().st_size), 1, ()),
            ]

            answer = solve_with_tools("How many rows are in the table?", evidences, root, {})

        self.assertEqual(answer, "2")

    def test_structure_does_not_sum_ambiguous_multi_table_rows(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            left = root / "left.csv"
            right = root / "right.csv"
            left.write_text("name\nA\nB\n", encoding="utf-8")
            right.write_text("name\nC\nD\nE\n", encoding="utf-8")
            evidences = [
                Evidence(FileRecord("left.csv", left, "table", ".csv", left.stat().st_size), 1, ()),
                Evidence(FileRecord("right.csv", right, "table", ".csv", right.stat().st_size), 1, ()),
            ]

            answer = solve_structure_query(
                "How many rows are in the dataset?",
                evidences,
                root,
                DETERMINISTIC_CONFIG,
            )

        self.assertIsNone(answer)

    def test_structure_counts_workbook_sheets(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            workbook = root / "book.xlsx"
            wb = openpyxl.Workbook()
            wb.active.title = "First"
            wb.create_sheet("Second")
            wb.save(workbook)
            wb.close()
            evidences = [
                Evidence(FileRecord("book.xlsx", workbook, "table", ".xlsx", workbook.stat().st_size), 1, ()),
            ]

            answer = solve_with_tools("How many sheets are in the workbook?", evidences, root, {})

        self.assertEqual(answer, "2")

    def test_router_prioritizes_structure_for_row_questions(self) -> None:
        plan = plan_query("How many rows are in the CSV table?")

        self.assertLess(plan.tool_names.index("structure_query"), plan.tool_names.index("table_query"))

    def test_router_uses_context_before_expensive_table_fallback(self) -> None:
        plan = plan_query("How many are the significant genes by acetylproteomics?")

        self.assertLess(plan.tool_names.index("context_rag"), plan.tool_names.index("table_query"))
        self.assertNotIn("table_query", plan.primary_tool_names)

    def test_router_prioritizes_structured_tools_for_explicit_table_questions(self) -> None:
        plan = plan_query(
            'Determine the correlation coefficient between the "Limit" and "Balance" columns in Credit.csv.'
        )

        self.assertIn("table_query", plan.primary_tool_names)
        self.assertLess(plan.tool_names.index("table_query"), plan.tool_names.index("context_rag"))

    def test_observation_counts_model_derived_matches(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            one = root / "one.png"
            many = root / "many.png"
            one.write_bytes(b"one")
            many.write_bytes(b"many")
            evidences = [
                Evidence(FileRecord("images/one.png", one, "image", ".png", one.stat().st_size), 1, ()),
                Evidence(FileRecord("images/many.png", many, "image", ".png", many.stat().st_size), 1, ()),
            ]

            class FakeClient:
                def __init__(self, _config, role):
                    self.role = role

                @property
                def available(self):
                    return self.role == "vision"

                def chat(self, messages, timeout=90):
                    content = messages[0]["content"][0]["text"]
                    return '{"matches": true}' if "one.png" in content else '{"matches": false}'

            with patch("lakeqa.query_tools.observations.solver.ModelClient", FakeClient):
                answer = solve_with_tools("How many images contain exactly one visible symbol?", evidences, root, {})

        self.assertEqual(answer, "1")

    def test_observation_counts_exactly_one_digit_from_ocr_description(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            text_dir = root / "index" / "text"
            text_dir.mkdir(parents=True)
            single_text = text_dir / "single.txt"
            many_text = text_dir / "many.txt"
            single_text.write_text("A light blue number '2'.\n[[{\"x\": 100, \"y\": 200}]]", encoding="utf-8")
            many_text.write_text("The numbers are 1, 2, 3, 4, and 5.", encoding="utf-8")
            single = root / "single.png"
            many = root / "many.png"
            single.write_bytes(b"single")
            many.write_bytes(b"many")
            evidences = [
                Evidence(FileRecord("images/single.png", single, "image", ".png", single.stat().st_size, "index/text/single.txt"), 1, ()),
                Evidence(FileRecord("images/many.png", many, "image", ".png", many.stat().st_size, "index/text/many.txt"), 1, ()),
            ]

            answer = solve_with_tools("How many images contain exactly one digit?", evidences, root, {})

        self.assertEqual(answer, "1")

    def test_observation_ignores_contract_text_for_non_collection_questions(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "table.csv"
            source.write_text("gene\nA\nB\n", encoding="utf-8")
            evidences = [
                Evidence(FileRecord("table.csv", source, "table", ".csv", source.stat().st_size), 1, ()),
            ]

            class FakeClient:
                def __init__(self, _config, _role):
                    pass

                @property
                def available(self):
                    return True

                def chat(self, messages, timeout=90):
                    raise AssertionError("Observation model should not be called")

            question = (
                "How many are the significant genes?\n\n"
                "Question contract:\n"
                "- Required answer format: count\n"
                "Obey the required answer format and language exactly."
            )
            with patch("lakeqa.query_tools.observations.solver.ModelClient", FakeClient):
                answer = solve_observation_query(question, evidences, root, {})

        self.assertIsNone(answer)
