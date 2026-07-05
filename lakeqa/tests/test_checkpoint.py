from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lakeqa.answer.checkpoint import run_signature
from lakeqa.contracts import RunConfig


class _Catalog:
    def __init__(self, parser_version: str):
        self.parser_version = parser_version

    def list_files(self) -> list[dict[str, str]]:
        return [
            {
                "path": "image.png",
                "content_hash": "a" * 64,
                "parser_version": self.parser_version,
                "config_fingerprint": "b" * 16,
            }
        ]


class RunSignatureTests(unittest.TestCase):
    def test_parser_change_invalidates_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            questions = Path(temporary) / "questions.csv"
            questions.write_text("STT,Question\n1,test\n", encoding="utf-8")

            before = run_signature(questions, RunConfig(), _Catalog("parser-1"))
            after = run_signature(questions, RunConfig(), _Catalog("parser-2"))

        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
