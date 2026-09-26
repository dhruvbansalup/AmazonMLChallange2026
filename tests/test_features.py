"""
Unit tests for Pairwise Feature Extraction Engine.
ML Challenge 2026
"""

import unittest
import numpy as np
from src.business_entity_resolution.models.features import (
    PairwiseFeatureExtractor,
    FEATURE_NAMES,
)


class TestPairwiseFeatureExtractor(unittest.TestCase):

    def setUp(self):
        self.extractor = PairwiseFeatureExtractor()

    def test_feature_vector_dimension(self):
        """Ensure computed feature vector matches declared FEATURE_NAMES length."""
        s1 = self.extractor.parse_entity(
            "S1-001", "Acme Corporation", "100 Pine St, Seattle", "US"
        )
        s2 = self.extractor.parse_entity(
            "S2-001", "Acme Corp", "100 Pine Street, Seattle, WA", "US"
        )
        vec = self.extractor.compute_features(s1, s2, rank=1)
        self.assertEqual(len(vec), len(FEATURE_NAMES))
        self.assertFalse(np.isnan(vec).any())

    def test_exact_match_features(self):
        """Identical entities should have maximum similarity scores."""
        s1 = self.extractor.parse_entity(
            "S1-001", "Apex Global Solutions LLC", "500 Market St", "US"
        )
        s2 = self.extractor.parse_entity(
            "S2-001", "Apex Global Solutions LLC", "500 Market St", "US"
        )
        vec = self.extractor.compute_features(s1, s2, rank=1)
        # name_exact_match is index 0
        self.assertEqual(vec[0], 1.0)
        # country_match is index 20
        self.assertEqual(vec[20], 1.0)


if __name__ == "__main__":
    unittest.main()
