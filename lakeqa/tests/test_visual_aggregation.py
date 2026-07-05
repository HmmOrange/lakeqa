from __future__ import annotations

import unittest

from lakeqa.solver.engine import _requires_visual_match_count, _visual_match_count
from lakeqa.solver.planner import QueryPlan


class VisualAggregationTests(unittest.TestCase):
    def test_collection_count_is_detected_without_affecting_single_image_questions(self) -> None:
        collection = QueryPlan(
            selected_groups=["number_image/*"], operation="visual", requires_vision=True
        )
        single = QueryPlan(
            selected_paths=["photo.png"], operation="visual", requires_vision=True
        )

        self.assertTrue(
            _requires_visual_match_count(
                'How many images in "number_image" contain a blue digit?', collection
            )
        )
        self.assertFalse(_requires_visual_match_count("Describe this image", single))

    def test_visual_matches_are_counted_in_python(self) -> None:
        notes = [
            {"path": "one.png", "primary_digit_count": 1, "primary_digit_colors": ["blue"]},
            {"path": "two.png", "primary_digit_count": 2, "primary_digit_colors": ["red"]},
            {"path": "three.png", "primary_digit_count": 1, "primary_digit_colors": ["cyan"]},
            {
                "path": "word.png",
                "primary_digit_count": 2,
                "primary_digit_colors": [],
                "finding": "The number '1' and the word 'ONE'; the word 'ONE' is outlined.",
            },
        ]

        self.assertEqual(_visual_match_count("How many contain exactly one digit?", notes), 3)
        self.assertEqual(_visual_match_count("How many contain a blue digit?", notes), 2)


if __name__ == "__main__":
    unittest.main()
