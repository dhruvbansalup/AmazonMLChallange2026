"""
Unit tests for Candidate Blocking and Indexing Module.
ML Challenge 2026
"""

import unittest
import pandas as pd
from src.business_entity_resolution.blocking.blocker import (
    BlockingIndex,
    CandidateBlocker,
)


class TestCandidateBlocker(unittest.TestCase):

    def setUp(self):
        # Sample target data (Source 2 and Source 3)
        self.s2_df = pd.DataFrame([
            {
                "entity_id": "S2-001",
                "business_name": "Acme Industrial Technologies Inc",
                "business_address": "123 Main Street, Suite 400, Seattle, WA 98101",
                "country": "US",
            },
            {
                "entity_id": "S2-002",
                "business_name": "Bharat Agro Traders Private Limited",
                "business_address": "Plot 45, MIDC Industrial Area, Pune 411018",
                "country": "India",
            },
            {
                "entity_id": "S2-003",
                "business_name": "Boulangerie Artisanale SAS",
                "business_address": "15 Rue de Paris, 75001 Paris",
                "country": "France",
            },
        ])

        self.s3_df = pd.DataFrame([
            {
                "entity_id": "S3-001",
                "business_name": "Acme Tech Corp",
                "business_address": "123 Main St, Seattle, Washington",
                "country": "US",
            },
            {
                "entity_id": "S3-002",
                "business_name": "Omega Global Logistics LLC",
                "business_address": "500 Logistics Parkway, Atlanta, GA",
                "country": "US",
            },
        ])

        self.index = BlockingIndex(max_token_frequency=100)
        self.index.build([self.s2_df, self.s3_df], verbose=False)
        self.blocker = CandidateBlocker(self.index, top_k=5)

    def test_country_partitioning(self):
        """Ensure candidates respect country boundaries."""
        # Query in US should only match US targets
        cands = self.blocker.get_candidates_for_entity(
            "S1-100", "Acme Technologies", "123 Main St", "US"
        )
        cand_ids = [cid for cid, _ in cands]
        self.assertIn("S2-001", cand_ids)
        self.assertIn("S3-001", cand_ids)
        self.assertNotIn("S2-002", cand_ids)  # India
        self.assertNotIn("S2-003", cand_ids)  # France

    def test_open_set_france_candidates(self):
        """Ensure candidates in France match French targets."""
        cands = self.blocker.get_candidates_for_entity(
            "S1-200", "Boulangerie Artisanale", "15 Rue de Paris", "France"
        )
        cand_ids = [cid for cid, _ in cands]
        self.assertIn("S2-003", cand_ids)
        self.assertNotIn("S2-001", cand_ids)

    def test_top_k_bound(self):
        """Ensure candidate list does not exceed top_k."""
        cands = self.blocker.get_candidates_for_entity(
            "S1-100", "Acme Tech", "Main St", "US"
        )
        self.assertLessEqual(len(cands), 5)


if __name__ == "__main__":
    unittest.main()
