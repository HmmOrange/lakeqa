import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from lakeqa.indexing.catalog import build_index, load_index, load_units
from lakeqa.indexing.documents import extract_document_text
from lakeqa.indexing.units import units_for_record
from lakeqa.models import FileRecord


class MarkItDownIndexingTest(TestCase):
    def test_supported_document_is_converted_with_markitdown(self) -> None:
        converter = Mock()
        converter.convert.return_value = SimpleNamespace(text_content="# Complete Markdown")
        with patch("lakeqa.indexing.documents.MarkItDown", return_value=converter):
            text = extract_document_text(Path("report.xlsx"))
        converter.convert.assert_called_once_with("report.xlsx")
        self.assertEqual(text, "# Complete Markdown")

    def test_legacy_office_document_is_modernized_before_markitdown(self) -> None:
        with patch("lakeqa.indexing.documents._convert_legacy_office", return_value="# Legacy slides") as convert:
            text = extract_document_text(Path("slides.ppt"))
        convert.assert_called_once_with(Path("slides.ppt"))
        self.assertEqual(text, "# Legacy slides")

    def test_units_include_summary_and_every_text_chunk(self) -> None:
        text = "\n\n".join(f"row {index}" for index in range(100))
        record = FileRecord("table.xlsx", Path("table.xlsx"), "table", ".xlsx", len(text))
        units = units_for_record(record, text, "table summary")
        self.assertEqual(sum(unit.kind == "text" for unit in units), 100)
        self.assertEqual([unit.content for unit in units if unit.kind == "summary"], ["table summary"])
        self.assertEqual([unit.content for unit in units if unit.kind == "text"][-1], "row 99")

    def test_chunk_limit_samples_across_the_complete_file(self) -> None:
        text = "\n\n".join(f"row {index}" for index in range(100))
        record = FileRecord("table.xlsx", Path("table.xlsx"), "table", ".xlsx", len(text))
        units = units_for_record(record, text, max_chunks=5)
        chunks = [unit.content for unit in units if unit.kind == "text"]

        self.assertEqual(len(chunks), 5)
        self.assertEqual(chunks[0], "row 0")
        self.assertEqual(chunks[-1], "row 99")

    def test_table_index_uses_complete_converted_markdown(self) -> None:
        complete = "header\n\n" + "\n\n".join(f"row {index}" for index in range(100))
        with TemporaryDirectory() as lake_dir, TemporaryDirectory() as work_dir:
            table = Path(lake_dir) / "table.xlsx"
            table.write_bytes(b"placeholder")
            with (
                patch("lakeqa.indexing.catalog.extract_document_text", return_value=complete),
                patch("lakeqa.indexing.catalog.summarize_markdown", return_value="summary"),
                patch(
                    "lakeqa.indexing.catalog.write_embeddings",
                    side_effect=lambda units, *_args, **_kwargs: sum(1 for _ in units),
                ),
            ):
                result = build_index(Path(lake_dir), Path(work_dir), {})
            units = load_units(Path(work_dir))

        self.assertEqual(result["embedded_units"], result["units"])
        self.assertIn("row 99", [unit.content for unit in units])
        self.assertEqual([unit.content for unit in units if unit.kind == "summary"], ["summary"])

    def test_image_ocr_text_is_indexed_as_searchable_units(self) -> None:
        with TemporaryDirectory() as lake_dir, TemporaryDirectory() as work_dir:
            image = Path(lake_dir) / "scan.png"
            image.write_bytes(b"placeholder")
            with (
                patch("lakeqa.indexing.catalog.extract_image_text", return_value=("visible OCR text", None)),
                patch("lakeqa.indexing.catalog.summarize_markdown", return_value="ocr summary"),
                patch("lakeqa.indexing.catalog.write_embeddings", return_value=0),
            ):
                build_index(Path(lake_dir), Path(work_dir), {})
            records = load_index(Path(work_dir))
            units = load_units(Path(work_dir))

        self.assertEqual(records[0].metadata["ocr"], True)
        self.assertIn("visible OCR text", [unit.content for unit in units])

    def test_files_are_indexed_concurrently_and_written_in_path_order(self) -> None:
        lock = threading.Lock()
        workers_started = threading.Event()
        active = 0
        max_active = 0

        def extract(path: Path) -> str:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                if active == 3:
                    workers_started.set()
            if not workers_started.wait(timeout=2):
                raise AssertionError("Three indexing workers did not start")
            with lock:
                active -= 1
            return path.stem

        with TemporaryDirectory() as lake_dir, TemporaryDirectory() as work_dir:
            lake = Path(lake_dir)
            for name in ("c.txt", "a.txt", "b.txt", "d.txt"):
                (lake / name).write_text(name, encoding="utf-8")
            with (
                patch("lakeqa.indexing.catalog.extract_document_text", side_effect=extract),
                patch("lakeqa.indexing.catalog.summarize_markdown", return_value="summary"),
                patch("lakeqa.indexing.catalog.write_embeddings", return_value=0),
            ):
                build_index(lake, Path(work_dir), {"indexing": {"concurrency": 3}})
            records = load_index(Path(work_dir))

        self.assertEqual(max_active, 3)
        self.assertEqual([record.path for record in records], ["a.txt", "b.txt", "c.txt", "d.txt"])

    def test_legacy_office_conversion_stays_on_the_main_thread(self) -> None:
        main_thread = threading.get_ident()
        conversion_threads: dict[str, int] = {}

        def extract(path: Path) -> str:
            conversion_threads[path.name] = threading.get_ident()
            return path.stem

        with TemporaryDirectory() as lake_dir, TemporaryDirectory() as work_dir:
            lake = Path(lake_dir)
            for name in ("legacy.doc", "slides.ppt", "notes.txt"):
                (lake / name).write_text(name, encoding="utf-8")
            with (
                patch("lakeqa.indexing.catalog.extract_document_text", side_effect=extract),
                patch("lakeqa.indexing.catalog.summarize_markdown", return_value="summary"),
                patch("lakeqa.indexing.catalog.write_embeddings", return_value=0),
            ):
                build_index(lake, Path(work_dir), {"indexing": {"concurrency": 3}})

        self.assertEqual(conversion_threads["legacy.doc"], main_thread)
        self.assertEqual(conversion_threads["slides.ppt"], main_thread)
        self.assertNotEqual(conversion_threads["notes.txt"], main_thread)
