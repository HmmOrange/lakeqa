from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

from lakeqa.cli import _default_submission_path, build_parser


class AnswerOutputTests(unittest.TestCase):
    def test_default_submission_path_uses_timestamped_results_directory(self) -> None:
        now = datetime(2026, 7, 5, 14, 3, 2, 123456, tzinfo=timezone.utc)

        self.assertEqual(
            _default_submission_path(now),
            Path("results/20260705-140302-123456/submission.csv"),
        )

    def test_answer_output_can_still_be_overridden(self) -> None:
        args = build_parser().parse_args(
            [
                "answer",
                "--questions",
                "questions.csv",
                "--lake",
                "Data-Lake",
                "--output",
                "custom.csv",
            ]
        )

        self.assertEqual(args.output, Path("custom.csv"))


if __name__ == "__main__":
    unittest.main()
