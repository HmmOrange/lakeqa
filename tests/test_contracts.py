from unittest import TestCase

from lakeqa.contracts import retrieval_query


class RetrievalQueryTest(TestCase):
    def test_compact_query_keeps_source_anchors_without_contract_prose(self) -> None:
        query = retrieval_query(
            'Find the limit in "Credit.csv".',
            {
                "language": "same as the user question",
                "answer_format": "natural_language",
                "quoted_terms": ["Credit.csv"],
                "path_hints": ["tables/Credit.csv"],
                "key_terms": ["limit", "balance"],
            },
        )

        self.assertIn('Find the limit in "Credit.csv".', query)
        self.assertIn("Quoted terms: Credit.csv", query)
        self.assertIn("Source hints: tables/Credit.csv", query)
        self.assertIn("Key terms: limit, balance", query)
        self.assertNotIn("Question contract", query)
        self.assertNotIn("Required answer format", query)
        self.assertNotIn("same as the user question", query)
