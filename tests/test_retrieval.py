import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from lakeqa.indexing.units import EvidenceUnit, unit_payload
from lakeqa.models import FileRecord
from lakeqa.retrieval.search import retrieve


class RetrievalSourceDiscoveryTest(TestCase):
    def test_source_summary_lifts_answer_chunk_from_matching_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            index_dir = workdir / "index"
            index_dir.mkdir()
            records = [
                FileRecord("finance/payroll.xlsx", Path("finance/payroll.xlsx"), "table", ".xlsx", 10),
                FileRecord("notes/random.txt", Path("notes/random.txt"), "document", ".txt", 10),
            ]
            units = [
                EvidenceUnit("payroll-file", "finance/payroll.xlsx", "file", "finance payroll xlsx", {}),
                EvidenceUnit("payroll-summary", "finance/payroll.xlsx", "summary", "aurora payroll workbook", {}),
                EvidenceUnit("payroll-text", "finance/payroll.xlsx", "text", "The final approved headcount is 42.", {}),
                EvidenceUnit("notes-text", "notes/random.txt", "text", "aurora payroll notes with no answer", {}),
            ]
            with (index_dir / "units.jsonl").open("w", encoding="utf-8") as handle:
                for unit in units:
                    handle.write(json.dumps(unit_payload(unit)) + "\n")

            evidences = retrieve(
                "In the aurora payroll workbook, what is the final approved headcount?",
                records,
                workdir,
                top_k=2,
                config={"retrieval": {"per_file_units": 2}},
            )

        self.assertIn("payroll-text", [evidence.unit_id for evidence in evidences])
        payroll_text = next(evidence for evidence in evidences if evidence.unit_id == "payroll-text")
        self.assertIn("source", payroll_text.reasons)

    def test_quoted_folder_scopes_collection(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            records = [
                FileRecord("number_image/1.png", Path("number_image/1.png"), "image", ".png", 10),
                FileRecord("number_image/2.png", Path("number_image/2.png"), "image", ".png", 10),
                FileRecord("other/1.png", Path("other/1.png"), "image", ".png", 10),
            ]

            evidences = retrieve('How many images are in "number_image"?', records, workdir, top_k=2)

        self.assertEqual([evidence.record.path for evidence in evidences], ["number_image/1.png", "number_image/2.png"])
        self.assertTrue(all(evidence.reasons == ("explicit-collection",) for evidence in evidences))

    def test_exact_filename_ranks_first(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            index_dir = workdir / "index"
            index_dir.mkdir()
            records = [
                FileRecord("tables/Credit.csv", Path("tables/Credit.csv"), "table", ".csv", 10),
                FileRecord("tables/Other.csv", Path("tables/Other.csv"), "table", ".csv", 10),
            ]
            units = [
                EvidenceUnit("credit", "tables/Credit.csv", "text", "limit balance", {}),
                EvidenceUnit("other", "tables/Other.csv", "text", "limit balance credit", {}),
            ]
            with (index_dir / "units.jsonl").open("w", encoding="utf-8") as handle:
                for unit in units:
                    handle.write(json.dumps(unit_payload(unit)) + "\n")

            evidences = retrieve("Use Credit.csv to compare Limit and Balance.", records, workdir, top_k=2)

        self.assertEqual(evidences[0].record.path, "tables/Credit.csv")
        self.assertIn("exact-file", evidences[0].reasons)

    def test_stem_match_ranks_above_unrelated_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            index_dir = workdir / "index"
            index_dir.mkdir()
            records = [
                FileRecord("sql/class_grades.sql", Path("sql/class_grades.sql"), "table", ".sql", 10),
                FileRecord("notes/grades.txt", Path("notes/grades.txt"), "document", ".txt", 10),
            ]
            units = [
                EvidenceUnit("sql", "sql/class_grades.sql", "text", "student scores", {}),
                EvidenceUnit("notes", "notes/grades.txt", "text", "student scores class grades", {}),
            ]
            with (index_dir / "units.jsonl").open("w", encoding="utf-8") as handle:
                for unit in units:
                    handle.write(json.dumps(unit_payload(unit)) + "\n")

            evidences = retrieve("Find the answer in class_grades.", records, workdir, top_k=2)

        self.assertEqual(evidences[0].record.path, "sql/class_grades.sql")
        self.assertIn("exact-stem", evidences[0].reasons)

    def test_broad_term_does_not_scope_collection(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            records = [
                FileRecord("number_image/1.png", Path("number_image/1.png"), "image", ".png", 10),
                FileRecord("other/1.png", Path("other/1.png"), "image", ".png", 10),
            ]

            evidences = retrieve('How many "image" files are there?', records, workdir, top_k=2)

        self.assertFalse(any(evidence.reasons == ("explicit-collection",) for evidence in evidences))

    def test_page_pattern_expands_neighboring_pages(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            index_dir = workdir / "index"
            index_dir.mkdir()
            records = [
                FileRecord(f"report/topic_16_page-{page:04d}.jpg", Path(f"p{page}.jpg"), "image", ".jpg", 10)
                for page in (11, 12, 13)
            ]
            records.append(FileRecord("other/random.jpg", Path("random.jpg"), "image", ".jpg", 10))
            units = [
                EvidenceUnit("p11", "report/topic_16_page-0011.jpg", "text", "background", {}),
                EvidenceUnit("p12", "report/topic_16_page-0012.jpg", "text", "airline finance target answer", {}),
                EvidenceUnit("p13", "report/topic_16_page-0013.jpg", "text", "background", {}),
                EvidenceUnit("random", "other/random.jpg", "text", "background", {}),
            ]
            with (index_dir / "units.jsonl").open("w", encoding="utf-8") as handle:
                for unit in units:
                    handle.write(json.dumps(unit_payload(unit)) + "\n")

            evidences = retrieve(
                "airline finance target answer",
                records,
                workdir,
                top_k=3,
                config={"retrieval": {"page_neighbor_limit": 2}},
            )

        self.assertEqual(
            [evidence.record.path for evidence in evidences],
            [
                "report/topic_16_page-0012.jpg",
                "report/topic_16_page-0011.jpg",
                "report/topic_16_page-0013.jpg",
            ],
        )
        self.assertIn("page-sibling", evidences[1].reasons)

    def test_non_page_image_does_not_expand(self) -> None:
        with TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            index_dir = workdir / "index"
            index_dir.mkdir()
            records = [
                FileRecord("images/scan_0012.jpg", Path("scan_0012.jpg"), "image", ".jpg", 10),
                FileRecord("images/scan_0011.jpg", Path("scan_0011.jpg"), "image", ".jpg", 10),
            ]
            units = [
                EvidenceUnit("scan12", "images/scan_0012.jpg", "text", "target answer", {}),
                EvidenceUnit("scan11", "images/scan_0011.jpg", "text", "background", {}),
            ]
            with (index_dir / "units.jsonl").open("w", encoding="utf-8") as handle:
                for unit in units:
                    handle.write(json.dumps(unit_payload(unit)) + "\n")

            evidences = retrieve("target answer", records, workdir, top_k=2)

        self.assertEqual([evidence.record.path for evidence in evidences], ["images/scan_0012.jpg"])
