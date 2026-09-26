"""
Unit tests for End-to-End Entity Resolution Pipeline.
ML Challenge 2026
"""

import os
import shutil
import tempfile
import unittest
import pandas as pd
from src.business_entity_resolution.pipeline import EntityResolutionPipeline


class TestEntityResolutionPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

        # Synthetic small training dataset
        self.train_s1 = pd.DataFrame([
            {"entity_id": "S1-1", "business_name": "Alpha Tech Inc", "business_address": "100 Broadway, NY", "country": "US"},
            {"entity_id": "S1-2", "business_name": "Beta Pharma Pvt Ltd", "business_address": "Plot 12, Hyderabad", "country": "India"},
            {"entity_id": "S1-3", "business_name": "Gamma Retail", "business_address": "50 Main St, Austin", "country": "US"},
        ])

        self.train_s2 = pd.DataFrame([
            {"entity_id": "S2-1", "business_name": "Alpha Technology Inc", "business_address": "100 Broadway, New York", "country": "US"},
            {"entity_id": "S2-2", "business_name": "Beta Pharmaceuticals Limited", "business_address": "Plot 12, Hyderabad", "country": "India"},
        ])

        self.train_s3 = pd.DataFrame([
            {"entity_id": "S3-1", "business_name": "Alpha Tech Corp", "business_address": "100 Broadway, NY", "country": "US"},
            {"entity_id": "S3-2", "business_name": "Unrelated Corp", "business_address": "999 Other St, Dallas", "country": "US"},
        ])

        self.train_gt = pd.DataFrame([
            {"source1_entity_id": "S1-1", "matched_entity_ids": "S2-1,S3-1"},
            {"source1_entity_id": "S1-2", "matched_entity_ids": "S2-2"},
            {"source1_entity_id": "S1-3", "matched_entity_ids": ""},  # Singleton
        ])

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_pipeline_fit_and_predict(self):
        pipeline = EntityResolutionPipeline(
            top_k_candidates=5,
            n_estimators=10,
            learning_rate=0.1,
        )

        fit_result = pipeline.fit(
            self.train_s1,
            self.train_s2,
            self.train_s3,
            self.train_gt,
            val_frac=0.33,
            verbose=False,
        )
        self.assertIn("optimal_threshold", fit_result)
        self.assertIn("blocking_recall", fit_result)

        # Predict on synthetic test set
        match_path, cand_path = pipeline.predict(
            test_s1_df=self.train_s1,
            test_s2_df=self.train_s2,
            test_s3_df=self.train_s3,
            output_dir=self.temp_dir,
            verbose=False,
        )

        self.assertTrue(os.path.isfile(match_path))
        self.assertTrue(os.path.isfile(cand_path))

        match_df = pd.read_csv(match_path, sep="\t")
        cand_df = pd.read_csv(cand_path, sep="\t")

        self.assertEqual(len(match_df), len(self.train_s1))
        self.assertEqual(len(cand_df), len(self.train_s1))
        self.assertListEqual(list(match_df.columns), ["source1_entity_id", "matched_entity_ids"])
        self.assertListEqual(list(cand_df.columns), ["source1_entity_id", "candidate_entity_ids"])


if __name__ == "__main__":
    unittest.main()
