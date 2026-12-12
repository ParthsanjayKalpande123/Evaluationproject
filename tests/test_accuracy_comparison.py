"""Tests for OCR and extraction accuracy comparison metrics."""

import unittest

from scripts.compare_ocr_pipeline_accuracy import score_predictions


class AccuracyComparisonTests(unittest.TestCase):
    def test_perfect_predictions_score_one_hundred_percent(self) -> None:
        references = {"Q1": "Answer one", "Q2": "Answer two"}

        metrics = score_predictions(references, references)

        self.assertEqual(metrics["sample_size"], 2)
        self.assertEqual(metrics["coverage_percent"], 100.0)
        self.assertEqual(metrics["character_accuracy_percent"], 100.0)
        self.assertEqual(metrics["word_accuracy_percent"], 100.0)
        self.assertEqual(metrics["normalized_edit_similarity_percent"], 100.0)

    def test_missing_predictions_count_as_empty_and_reduce_coverage(self) -> None:
        references = {"Q1": "A", "Q2": "B"}

        metrics = score_predictions(references, {"Q1": "A"})

        self.assertEqual(metrics["sample_size"], 2)
        self.assertEqual(metrics["coverage_percent"], 50.0)
        self.assertEqual(metrics["character_accuracy_percent"], 50.0)
        self.assertEqual(metrics["word_accuracy_percent"], 50.0)
        self.assertEqual(metrics["normalized_edit_similarity_percent"], 50.0)

    def test_character_and_word_scores_are_not_clipped(self) -> None:
        metrics = score_predictions({"Q1": "A"}, {"Q1": "A much longer string"})

        self.assertLess(metrics["character_accuracy_percent"], 0)
        self.assertLess(metrics["word_accuracy_percent"], 0)
        self.assertGreaterEqual(metrics["normalized_edit_similarity_percent"], 0)


if __name__ == "__main__":
    unittest.main()
