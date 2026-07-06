from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from lakeqa.decomposition import QueryNode, answer_with_dag
from lakeqa.models import Evidence, FileRecord
from lakeqa.retrieval.search import select_useful_evidences


def _evidence(path: str, content: str) -> Evidence:
    record = FileRecord(path, Path(path), "document", "text/plain", len(content))
    return Evidence(record, 1.0, ("test",), path, content)


class DagEvidenceTest(TestCase):
    def test_selected_dependency_evidence_is_passed_to_child(self) -> None:
        first = _evidence("first.txt", "first fact")
        second = _evidence("second.txt", "second fact")
        nodes = [
            QueryNode("first", "Find the first fact"),
            QueryNode("final", "Combine the facts", ("first",)),
        ]
        solver_inputs: list[list[Evidence]] = []

        def fake_solve(_question, evidences, _workdir, _config):
            solver_inputs.append(evidences)
            return "first answer" if len(solver_inputs) == 1 else "final answer"

        with (
            TemporaryDirectory() as temp_dir,
            patch("lakeqa.decomposition.decompose_question", return_value=(nodes, "test")),
            patch("lakeqa.decomposition.retrieve", side_effect=[[first], [second]]),
            patch("lakeqa.decomposition.solve", side_effect=fake_solve),
            patch(
                "lakeqa.decomposition.select_useful_evidences",
                side_effect=[[first], [first, second]],
            ),
        ):
            answer, evidences, trace = answer_with_dag(
                "Combine the facts", [], Path(temp_dir), 8, {}
            )

        self.assertEqual(answer, "final answer")
        self.assertEqual(solver_inputs, [[first], [first, second]])
        self.assertEqual(evidences, [first, second])
        self.assertEqual(trace["nodes"][1]["retrieved_evidences"][0]["path"], "second.txt")
        self.assertEqual(
            [item["path"] for item in trace["nodes"][1]["evidences"]],
            ["first.txt", "second.txt"],
        )

    def test_llm_selects_supporting_evidence(self) -> None:
        first = _evidence("first.txt", "irrelevant")
        second = _evidence("second.txt", "supporting fact")
        client = Mock(available=True)
        client.chat.return_value = '{"evidence_ids": ["E1"]}'

        with patch("lakeqa.retrieval.search.ModelClient", return_value=client):
            selected = select_useful_evidences("question", "answer", [first, second], {})

        self.assertEqual(selected, [second])

    def test_invalid_selection_keeps_candidates(self) -> None:
        evidences = [_evidence("first.txt", "fact")]
        client = Mock(available=True)
        client.chat.return_value = "not json"

        with patch("lakeqa.retrieval.search.ModelClient", return_value=client):
            selected = select_useful_evidences("question", "answer", evidences, {})

        self.assertEqual(selected, evidences)
