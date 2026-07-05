from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lakeqa.indexing.documents import extract_legacy_ppt
from lakeqa.indexing.types import ExtractionResult, IndexUnit


class LegacyPowerPointTests(unittest.TestCase):
    def test_converts_to_pdf_before_pptx(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "slides.ppt"
            source.write_bytes(b"legacy presentation")

            def convert(command: list[str], **_: object) -> object:
                output_format = command[command.index("--convert-to") + 1]
                output_dir = Path(command[command.index("--outdir") + 1])
                (output_dir / f"slides.{output_format}").write_bytes(b"converted")
                return type("Completed", (), {"returncode": 0, "stderr": ""})()

            extracted = ExtractionResult(units=[IndexUnit("page:1", "pdf_text", "converted text")])
            with (
                patch("lakeqa.indexing.documents.shutil.which", return_value="soffice"),
                patch("lakeqa.indexing.documents.subprocess.run", side_effect=convert) as run,
                patch("lakeqa.indexing.documents.extract_pdf", return_value=extracted) as extract_pdf,
            ):
                result = extract_legacy_ppt(source, root / "artifacts")

            self.assertEqual(run.call_args.args[0][3], "pdf")
            extract_pdf.assert_called_once()
            self.assertEqual(result.metadata["converted_format"], "pdf")
            self.assertEqual(result.units[0].content, "converted text")


if __name__ == "__main__":
    unittest.main()
