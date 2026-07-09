from pathlib import Path
from unittest import TestCase

from lakeqa.models import Evidence, FileRecord
from lakeqa.support import _parse_support_reply, judge_support


def _evidence(path: str, content: str) -> Evidence:
    record = FileRecord(path, Path(path), "document", "text/plain", len(content))
    return Evidence(record, 1.0, ("test",), path, content)


class SupportDecisionTest(TestCase):
    def test_parses_supported_json(self) -> None:
        decision = _parse_support_reply(
            '{"supported": true, "answer": "42", "supporting_evidence_ids": ["E0"]}',
            1,
        )

        self.assertIsNotNone(decision)
        self.assertTrue(decision.supported)
        self.assertEqual(decision.answer, "42")
        self.assertEqual(decision.supporting_evidence_ids, ["E0"])

    def test_unsupported_json_keeps_retry_query(self) -> None:
        decision = _parse_support_reply(
            '{"supported": false, "supporting_evidence_ids": ["E0"], "missing_information": "needle", "retry_query": "find needle"}',
            1,
        )

        self.assertIsNotNone(decision)
        self.assertFalse(decision.supported)
        self.assertEqual(decision.supporting_evidence_ids, [])
        self.assertEqual(decision.retry_query, "find needle")

    def test_malformed_reply_falls_back_safely(self) -> None:
        self.assertIsNone(_parse_support_reply("not json", 1))

    def test_no_model_fallback_does_not_pass_empty_evidence(self) -> None:
        decision = judge_support("What is the answer?", {}, [], {}, draft_answer="42")

        self.assertFalse(decision.supported)
        self.assertEqual(decision.supporting_evidence_ids, [])

    def test_no_model_fallback_requires_answer_support(self) -> None:
        evidence = _evidence("facts.txt", "The decisive answer is forty two.")
        decision = judge_support("What is the decisive answer?", {}, [evidence], {}, draft_answer="forty two")

        self.assertTrue(decision.supported)
        self.assertEqual(decision.supporting_evidence_ids, ["E0"])
