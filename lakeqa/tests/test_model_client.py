from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from lakeqa.solver.model_client import _required_fields_from_truncated_json


class AudioConfigTests(unittest.TestCase):
    def test_role_keys_are_scoped_to_their_requests(self) -> None:
        from lakeqa.contracts import RunConfig
        from lakeqa.solver.budget import BudgetLedger
        from lakeqa.solver.model_client import OpenAICompatibleClient

        with tempfile.TemporaryDirectory() as temporary:
            config = RunConfig(audio_api_key="audio-secret", embedding_api_key="embedding-secret")
            client = OpenAICompatibleClient(config, Path(temporary), BudgetLedger(config))
            self.assertNotIn("Authorization", client._headers())
            self.assertEqual(client._headers(config.audio_api_key)["Authorization"], "Bearer audio-secret")
            self.assertEqual(
                client._headers(config.embedding_api_key)["Authorization"],
                "Bearer embedding-secret",
            )


class TruncatedJsonTests(unittest.TestCase):
    def test_recovers_only_complete_required_fields(self) -> None:
        schema = {
            "properties": {
                "answer": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["answer", "confidence"],
        }
        value = '{"answer":"forty", "confidence":0.9, "extra":"unfinished'
        self.assertEqual(
            _required_fields_from_truncated_json(value, schema),
            {"answer": "forty", "confidence": 0.9},
        )
        self.assertIsNone(
            _required_fields_from_truncated_json('{"answer":"forty", "confidence":', schema)
        )

    @patch("lakeqa.solver.model_client.requests.post")
    def test_text_json_retries_malformed_output_to_configured_limit(self, post: Mock) -> None:
        from lakeqa.contracts import RunConfig
        from lakeqa.solver.budget import BudgetLedger
        from lakeqa.solver.model_client import OpenAICompatibleClient

        responses = []
        for content in ("not json", "still not json", '{"answer":"ok"}'):
            response = Mock(ok=True, status_code=200)
            response.json.return_value = {
                "choices": [{"message": {"content": content}}], "usage": {}
            }
            responses.append(response)
        post.side_effect = responses
        with tempfile.TemporaryDirectory() as temporary:
            config = RunConfig(
                text_model="model", text_base_url="http://model.test/v1", max_retry=2
            )
            client = OpenAICompatibleClient(config, Path(temporary), BudgetLedger(config))
            result, _ = client.text_json(
                "system", "user", "answer", {"type": "object", "required": ["answer"]}
            )

        self.assertEqual(result, {"answer": "ok"})
        self.assertEqual(post.call_count, 3)


if __name__ == "__main__":
    unittest.main()
