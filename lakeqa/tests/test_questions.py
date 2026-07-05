from __future__ import annotations

import tempfile
import unicodedata
import unittest
from pathlib import Path

from lakeqa.indexing.text import repair_mojibake
from lakeqa.questions import infer_answer_contract, read_questions


class UnicodeQuestionTests(unittest.TestCase):
    def test_repair_mojibake_normalizes_without_damaging_valid_vietnamese(self) -> None:
        valid = "Học bổng nào có số lượng suất nhiều nhất?"
        decomposed = unicodedata.normalize("NFD", valid)
        damaged = valid.encode("utf-8").decode("latin-1")

        self.assertEqual(repair_mojibake(valid), valid)
        self.assertEqual(repair_mojibake(decomposed), valid)
        self.assertEqual(repair_mojibake(damaged), valid)

    def test_read_questions_and_contract_keep_vietnamese_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "questions.csv"
            path.write_text(
                'id,question\n1,"Học bổng nào? Trả lời bằng chữ hoa và làm tròn 2 chữ số."\n',
                encoding="utf-8-sig",
            )
            question = read_questions(path)[0].question

        self.assertEqual(
            question,
            "Học bổng nào? Trả lời bằng chữ hoa và làm tròn 2 chữ số.",
        )
        contract = infer_answer_contract(question)
        self.assertTrue(contract.uppercase_only)
        self.assertEqual(contract.rounding_digits, 2)


if __name__ == "__main__":
    unittest.main()
