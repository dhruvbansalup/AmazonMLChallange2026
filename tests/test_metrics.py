"""
Unit tests for official evaluation metric F_0.5 and evaluation harness.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from business_entity_resolution.evaluation.metrics import (
    compute_entity_metrics,
    evaluate_predictions
)


class TestMetrics(unittest.TestCase):
    def test_problem_statement_example(self):
        """
        Verify the exact worked example from the problem statement:
        Pred: [S2-00047, S2-00193, S3-00812]
        Truth: [S2-00047, S3-00812]
        Precision = 2/3, Recall = 1.0, F_0.5 = 0.714
        """
        pred = {"S2-00047", "S2-00193", "S3-00812"}
        truth = {"S2-00047", "S3-00812"}

        prec, rec, f05 = compute_entity_metrics(pred, truth)
        self.assertAlmostEqual(prec, 2 / 3, places=3)
        self.assertAlmostEqual(rec, 1.0, places=3)
        self.assertAlmostEqual(f05, 0.714, places=3)

    def test_singletons(self):
        # Correct singleton prediction -> 1.0
        prec, rec, f05 = compute_entity_metrics(set(), set())
        self.assertEqual(f05, 1.0)
        self.assertEqual(prec, 1.0)
        self.assertEqual(rec, 1.0)

        # False merge on singleton -> 0.0
        prec_fm, rec_fm, f05_fm = compute_entity_metrics({"S2-00001"}, set())
        self.assertEqual(f05_fm, 0.0)

    def test_evaluate_predictions_macro(self):
        gt = {
            "S1-001": {"S2-001", "S3-001"},  # 2 targets
            "S1-002": set(),                 # singleton
            "S1-003": {"S2-003"},            # 1 target
        }
        # Pred:
        # S1-001: [S2-001, S3-001] -> perfect 1.0
        # S1-002: [] -> perfect singleton 1.0
        # S1-003: [] -> missed match (0.0)
        preds = {
            "S1-001": {"S2-001", "S3-001"},
            "S1-002": set(),
            "S1-003": set(),
        }

        res = evaluate_predictions(preds, gt)
        # Macro F0.5 should be (1.0 + 1.0 + 0.0) / 3 = 0.6667
        self.assertAlmostEqual(res["macro_f05"], 0.6667, places=4)
        self.assertEqual(res["singleton_accuracy"], 1.0)
        self.assertEqual(res["total_singletons"], 1)
        self.assertEqual(res["correct_singletons"], 1)


if __name__ == "__main__":
    unittest.main()
