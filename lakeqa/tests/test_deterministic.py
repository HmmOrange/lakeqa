from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lakeqa.contracts import QuestionRecord, RunConfig
from lakeqa.indexing.catalog import Catalog
from lakeqa.retrieval.search import Retriever
from lakeqa.solver.deterministic import DeterministicSolver


class DeterministicTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lake = self.root / "lake"
        self.work = self.root / "work"
        self.lake.mkdir()
        (self.lake / "Credit.csv").write_text(
            "Limit,Balance\n1,2\n2,4\n3,6\n", encoding="utf-8"
        )
        (self.lake / "class_grades.sql").write_text(
            "CREATE TABLE scores(class_name VARCHAR, math_score DOUBLE);"
            "INSERT INTO scores VALUES ('10A1', 7.0), ('10A1', 8.0);",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_correlation_and_sql_multiple_choice(self) -> None:
        with Catalog(self.work) as catalog:
            catalog.ingest(self.lake, RunConfig(local_ocr=False))
            retriever = Retriever(catalog)
            solver = DeterministicSolver(catalog, self.lake)
            correlation = QuestionRecord(
                "1",
                'Calculate the Pearson correlation between "Limit" and "Balance" in Credit.csv, rounded to two decimal places.',
                0,
            )
            result = solver.solve(correlation, retriever.retrieve(correlation.question))
            self.assertIsNotNone(result)
            self.assertEqual(result.answer, "1.00")

            average = QuestionRecord(
                "2",
                "Average math score for class 10A1?\nA. 7.0\nB. 7.5\nC. 8.0",
                1,
            )
            result = solver.solve(average, retriever.retrieve(average.question))
            self.assertIsNotNone(result)
            self.assertEqual(result.answer, "B")


if __name__ == "__main__":
    unittest.main()
