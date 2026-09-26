"""
Unit tests for Transformer & Hybrid Entity Resolution Models.
ML Challenge 2026
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.business_entity_resolution.models.transformer_encoder import (
    format_entity_text,
)
from src.business_entity_resolution.models.hybrid_matcher import (
    HybridEntityMatcher,
)
from src.business_entity_resolution.pipeline import EntityResolutionPipeline


class TestHybridModels(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_format_entity_text(self):
        """Verify format_entity_text structure and handling of missing fields."""
        text = format_entity_text("Acme Corp", "123 Main St", "US")
        self.assertIn("Business: Acme Corp", text)
        self.assertIn("Address: 123 Main St", text)
        self.assertIn("Country: US", text)

        # Missing address
        text_missing = format_entity_text("Beta Ltd", None, "India")
        self.assertIn("Business: Beta Ltd", text_missing)
        self.assertIn("Address: Unknown Address", text_missing)

    def test_hybrid_matcher_initialization_and_fit(self):
        """Test HybridEntityMatcher GBDT training and probability prediction."""
        matcher = HybridEntityMatcher(
            fusion_mode="blend",
            n_estimators=10,
            learning_rate=0.1,
        )

        X = np.random.rand(20, 22).astype(np.float32)
        y = np.random.randint(0, 2, size=20).astype(np.int32)
        pairs = [("Text A", "Text B")] * 20

        matcher.fit(X, pairs, y, epochs=1, verbose=False)
        probs = matcher.predict_proba(X, pairs)
        self.assertEqual(len(probs), 20)
        self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())

        # Test save and load
        save_path = os.path.join(self.temp_dir, "hybrid_model.joblib")
        matcher.save(save_path)
        self.assertTrue(os.path.isfile(save_path))

        loaded = HybridEntityMatcher.load(save_path)
        self.assertEqual(loaded.fusion_mode, "blend")
        self.assertEqual(loaded.optimal_threshold, matcher.optimal_threshold)

    def test_pipeline_hybrid_mode(self):
        """Test EntityResolutionPipeline instantiated in hybrid mode."""
        pipeline = EntityResolutionPipeline(
            model_type="hybrid",
            top_k_candidates=5,
            n_estimators=10,
        )
        self.assertEqual(pipeline.model_type, "hybrid")
        self.assertIsInstance(pipeline.matcher, HybridEntityMatcher)


if __name__ == "__main__":
    unittest.main()
