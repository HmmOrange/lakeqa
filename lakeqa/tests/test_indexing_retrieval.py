from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import openpyxl
from PIL import Image

from lakeqa.contracts import RunConfig
from lakeqa.indexing.catalog import Catalog
from lakeqa.indexing.embeddings import ensure_file_embeddings
from lakeqa.indexing.media import extract_image
from lakeqa.retrieval.search import Retriever


class IndexingRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lake = self.root / "lake"
        self.work = self.root / "work"
        self.lake.mkdir()
        (self.lake / "notes.txt").write_text("Minh Hoa river cleanup community project", encoding="utf-8")
        (self.lake / "scores.csv").write_text("name,score\nAn,8.5\nBinh,7.0\n", encoding="utf-8")
        images = self.lake / "number_image"
        images.mkdir()
        Image.new("RGB", (20, 10), "blue").save(images / "one.png")

        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Summary"
        sheet.append(["Name", "Percent", "Formula"])
        sheet.append(["A", 0.25, "=B2*100"])
        sheet["B2"].number_format = "0%"
        sheet["A2"].comment = openpyxl.comments.Comment("important", "tester")
        sheet.merge_cells("A4:B4")
        sheet.row_dimensions[3].hidden = True
        sheet.column_dimensions["C"].hidden = True
        hidden = workbook.create_sheet("Hidden data")
        hidden.sheet_state = "hidden"
        hidden.append(["key", "value"])
        workbook.save(self.lake / "book.xlsx")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_incremental_catalog_preserves_workbook_layout(self) -> None:
        config = RunConfig(local_ocr=False, workbook_preview_rows=20, parquet_max_cells=1000)
        with Catalog(self.work) as catalog:
            first = catalog.ingest(self.lake, config)
            self.assertEqual(first.discovered, 4)
            self.assertEqual(first.indexed, 4)
            book = catalog.get_file("book.xlsx")
            self.assertIsNotNone(book)
            sheets = book["metadata"]["sheets"]
            self.assertEqual([item["state"] for item in sheets], ["visible", "hidden"])
            summary = sheets[0]
            self.assertIn("A4:B4", summary["merged_ranges"])
            self.assertIn(3, summary["hidden_rows"])
            self.assertIn("C", summary["hidden_columns"])
            self.assertEqual(summary["formula_samples"][0]["cell"], "C2")
            self.assertTrue(summary["comments"])
            self.assertTrue(Path(summary["parquet"]).is_file())

            second = catalog.ingest(self.lake, config)
            self.assertEqual(second.unchanged, 4)
            self.assertEqual(second.indexed, 0)

            (self.lake / "notes.txt").write_text("changed river cleanup", encoding="utf-8")
            third = catalog.ingest(self.lake, config)
            self.assertEqual(third.indexed, 1)
            self.assertEqual(third.unchanged, 3)

    def test_retrieval_and_explicit_collection(self) -> None:
        config = RunConfig(local_ocr=False)
        with Catalog(self.work) as catalog:
            catalog.ingest(self.lake, config)
            retriever = Retriever(catalog)
            results = retriever.retrieve("What happened in the Minh Hoa river project?", top_k=3)
            self.assertEqual(results[0].path, "notes.txt")
            collection = retriever.collection_for('How many images in "number_image" are blue?')
            self.assertIsNotNone(collection)
            self.assertEqual(collection[0], "number_image/*")

    @patch("lakeqa.indexing.media.requests.post")
    def test_image_uses_vision_ocr_when_local_ocr_is_unavailable(self, post: Mock) -> None:
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": '{"text":"SHINNYO scholarship 30 awards"}'}}]
        }
        post.return_value = response
        config = RunConfig(
            local_ocr=False,
            vision_ocr=True,
            vision_model="ocr-model",
            vision_base_url="http://vision.test/v1",
        )

        result = extract_image(self.lake / "number_image" / "one.png", config)

        self.assertEqual(result.metadata["ocr_status"], "ok")
        self.assertEqual(result.metadata["ocr_engine"], "ocr-model")
        self.assertEqual(result.units[-1].kind, "ocr")
        self.assertIn("SHINNYO", result.units[-1].content)
        post.assert_called_once()

    @patch("lakeqa.indexing.media.requests.post")
    def test_image_accepts_plain_text_from_ocr_server(self, post: Mock) -> None:
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": "SHINNYO scholarship 30 awards"}}]
        }
        post.return_value = response
        config = RunConfig(
            local_ocr=False,
            vision_ocr=True,
            vision_model="ocr-model",
            vision_base_url="http://vision.test/v1",
        )

        result = extract_image(self.lake / "number_image" / "one.png", config)

        self.assertEqual(result.metadata["ocr_status"], "ok")
        self.assertEqual(result.units[-1].content, "SHINNYO scholarship 30 awards")

    @patch("lakeqa.indexing.media.requests.post")
    def test_tall_image_is_ocrd_in_readable_tiles(self, post: Mock) -> None:
        tall = self.lake / "tall.png"
        Image.new("RGB", (100, 250), "white").save(tall)
        response = Mock()
        response.json.side_effect = [
            {"choices": [{"message": {"content": '{"text":"top"}'}}]},
            {"choices": [{"message": {"content": '{"text":"middle"}'}}]},
            {"choices": [{"message": {"content": '{"text":"bottom"}'}}]},
        ]
        post.return_value = response
        config = RunConfig(
            local_ocr=False,
            vision_ocr=True,
            vision_model="ocr-model",
            vision_base_url="http://vision.test/v1",
        )

        result = extract_image(tall, config)

        self.assertEqual(result.units[-1].content, "top\nmiddle\nbottom")
        self.assertEqual(post.call_count, 3)

    def test_summary_samples_across_text_and_workbook(self) -> None:
        paragraphs = [f"section {index} " + ("word " * 1300) for index in range(18)]
        paragraphs[-1] += " TERMINAL_TEXT_MARKER"
        (self.lake / "long.txt").write_text("\n\n".join(paragraphs), encoding="utf-8")

        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Long sheet"
        sheet.append(["key", "value"])
        for row in range(1, 601):
            sheet.append([row, "TERMINAL_SHEET_MARKER" if row == 600 else f"value-{row}"])
        workbook.save(self.lake / "long.xlsx")

        config = RunConfig(local_ocr=False, workbook_preview_rows=10, parquet_max_cells=10)
        with Catalog(self.work) as catalog:
            catalog.ingest(self.lake, config)
            text_summary = catalog.get_units("long.txt", limit=1)[0]
            sheet_summary = catalog.get_units("long.xlsx", limit=1)[0]
            self.assertEqual(text_summary["kind"], "retrieval_summary")
            self.assertIn("TERMINAL_TEXT_MARKER", text_summary["content"])
            self.assertIn("TERMINAL_SHEET_MARKER", sheet_summary["content"])
            embedding = next(
                item for item in catalog.embedding_documents("test-model") if item["path"] == "long.xlsx"
            )
            self.assertIn("TERMINAL_SHEET_MARKER", embedding["text"])

    def test_summary_records_cross_file_relations(self) -> None:
        (self.lake / "overview.md").write_text(
            "See [details](details.txt) for the measurements.", encoding="utf-8"
        )
        (self.lake / "details.txt").write_text("measurement 42", encoding="utf-8")

        with Catalog(self.work) as catalog:
            catalog.ingest(self.lake, RunConfig(local_ocr=False))
            record = catalog.get_file("overview.md")
            summary = catalog.get_units("overview.md", limit=1)[0]["content"]

        self.assertEqual(record["metadata"]["related_files"], ["details.txt"])
        self.assertIn("Related files for cross-file synthesis: details.txt", summary)

    def test_focused_context_keeps_relevant_snippets(self) -> None:
        (self.lake / "scholarships.txt").write_text(
            "UNRELATED_MARKER weather and football.\n\n"
            "Học bổng SHINNYO, Nhật Bản. Số lượng 130 suất học bổng.\n\n"
            "UNRELATED_END recipes and gardening.",
            encoding="utf-8",
        )
        question = "Học bổng nào có số lượng suất nhiều nhất?"
        with Catalog(self.work) as catalog:
            catalog.ingest(self.lake, RunConfig(local_ocr=False))
            retriever = Retriever(catalog)
            candidates = retriever.retrieve(question, top_k=4)
            context = retriever.focused_context(question, candidates, max_chars=2000)

        self.assertIn("SHINNYO", context)
        self.assertIn("130 suất", context)
        self.assertNotIn("UNRELATED_MARKER", context)
        self.assertNotIn("UNRELATED_END", context)

    def test_embedding_batches_respect_server_limit(self) -> None:
        for index in range(65):
            (self.lake / f"file-{index}.txt").write_text(f"content {index}", encoding="utf-8")

        batch_sizes: list[int] = []

        def embed(texts: list[str]) -> tuple[list[list[float]], bool]:
            batch_sizes.append(len(texts))
            return [[float(index)] for index, _ in enumerate(texts)], False

        with Catalog(self.work) as catalog:
            catalog.ingest(self.lake, RunConfig(local_ocr=False))
            ensure_file_embeddings(catalog, "test-model", embed)

        self.assertEqual(batch_sizes, [8] * 8 + [5])


if __name__ == "__main__":
    unittest.main()
