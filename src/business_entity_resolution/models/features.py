"""
Business Entity Resolution — Pairwise Feature Extraction Engine
ML Challenge 2026

Extracts comprehensive, vectorized pairwise similarity features between Source 1
and candidate records (Source 2 / Source 3). Uses RapidFuzz and token/n-gram
set similarities for optimal speed and signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.business_entity_resolution.preprocessing.normalize import (
    EntityNormalizer,
    clean_text,
    tokenize,
    standardize_address_tokens,
    extract_legal_suffix,
    extract_house_number,
    extract_postal_code,
    get_char_ngrams,
)


FEATURE_NAMES = [
    "name_exact_match",
    "name_fuzz_ratio",
    "name_token_sort_ratio",
    "name_token_set_ratio",
    "name_token_jaccard",
    "name_char3gram_jaccard",
    "name_len_diff_ratio",
    "name_base_match",
    "legal_suffix_match",
    "address_fuzz_ratio",
    "address_token_sort_ratio",
    "address_token_set_ratio",
    "address_token_jaccard",
    "address_char3gram_jaccard",
    "address_len_diff_ratio",
    "house_number_match",
    "postal_code_match",
    "combined_token_jaccard",
    "is_source2",
    "is_source3",
    "country_match",
    "reciprocal_rank",
]


def jaccard_similarity(set_a: Set[Any], set_b: Set[Any]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


@dataclass
class PairFeatures:
    source1_id: str
    target_id: str
    feature_vector: np.ndarray
    label: Optional[int] = None


class PairwiseFeatureExtractor:
    """
    High-throughput pairwise feature extractor for entity matching candidate pairs.
    """

    def __init__(self, normalizer: Optional[EntityNormalizer] = None):
        self.normalizer = normalizer or EntityNormalizer()
        # Fast cache for preprocessed records: entity_id -> dict of parsed components
        self._cache: Dict[str, Dict[str, Any]] = {}

    def parse_entity(
        self,
        entity_id: str,
        name: str,
        address: str,
        country: str,
    ) -> Dict[str, Any]:
        """Parse and cache entity fields for fast repeated pairwise comparisons."""
        if entity_id in self._cache:
            return self._cache[entity_id]

        c_name = clean_text(name)
        c_addr = clean_text(address)
        base_name, suffix = extract_legal_suffix(c_name)

        name_toks = set(tokenize(c_name))
        addr_toks = set(standardize_address_tokens(tokenize(c_addr)))
        name_3g = set(get_char_ngrams(c_name, 3))
        addr_3g = set(get_char_ngrams(c_addr, 3))

        house = extract_house_number(address)
        postal = extract_postal_code(address, country=country)

        record = {
            "entity_id": entity_id,
            "name": c_name,
            "address": c_addr,
            "country": country.strip().upper(),
            "base_name": base_name,
            "suffix": suffix,
            "name_tokens": name_toks,
            "addr_tokens": addr_toks,
            "name_3grams": name_3g,
            "addr_3grams": addr_3g,
            "house_number": house,
            "postal_code": postal,
        }
        self._cache[entity_id] = record
        return record

    def compute_features(
        self,
        s1_rec: Dict[str, Any],
        tgt_rec: Dict[str, Any],
        rank: int = 1,
    ) -> np.ndarray:
        """
        Compute feature vector between parsed Source 1 and Target records.
        """
        # Name similarities
        s1_name = s1_rec["name"]
        tgt_name = tgt_rec["name"]

        name_exact = 1.0 if s1_name and s1_name == tgt_name else 0.0
        name_fuzz = fuzz.ratio(s1_name, tgt_name) / 100.0 if s1_name and tgt_name else 0.0
        name_sort = fuzz.token_sort_ratio(s1_name, tgt_name) / 100.0 if s1_name and tgt_name else 0.0
        name_set = fuzz.token_set_ratio(s1_name, tgt_name) / 100.0 if s1_name and tgt_name else 0.0
        name_jaccard = jaccard_similarity(s1_rec["name_tokens"], tgt_rec["name_tokens"])
        name_3g_jaccard = jaccard_similarity(s1_rec["name_3grams"], tgt_rec["name_3grams"])

        max_name_len = max(len(s1_name), len(tgt_name), 1)
        name_len_diff = abs(len(s1_name) - len(tgt_name)) / max_name_len

        base_match = (
            1.0 if s1_rec["base_name"] and s1_rec["base_name"] == tgt_rec["base_name"] else 0.0
        )
        if s1_rec["suffix"] and tgt_rec["suffix"]:
            suffix_match = 1.0 if s1_rec["suffix"] == tgt_rec["suffix"] else 0.0
        elif not s1_rec["suffix"] and not tgt_rec["suffix"]:
            suffix_match = 0.5
        else:
            suffix_match = 0.25

        # Address similarities
        s1_addr = s1_rec["address"]
        tgt_addr = tgt_rec["address"]

        addr_fuzz = fuzz.ratio(s1_addr, tgt_addr) / 100.0 if s1_addr and tgt_addr else 0.0
        addr_sort = fuzz.token_sort_ratio(s1_addr, tgt_addr) / 100.0 if s1_addr and tgt_addr else 0.0
        addr_set = fuzz.token_set_ratio(s1_addr, tgt_addr) / 100.0 if s1_addr and tgt_addr else 0.0
        addr_jaccard = jaccard_similarity(s1_rec["addr_tokens"], tgt_rec["addr_tokens"])
        addr_3g_jaccard = jaccard_similarity(s1_rec["addr_3grams"], tgt_rec["addr_3grams"])

        max_addr_len = max(len(s1_addr), len(tgt_addr), 1)
        addr_len_diff = abs(len(s1_addr) - len(tgt_addr)) / max_addr_len

        # House number match
        h1, h2 = s1_rec["house_number"], tgt_rec["house_number"]
        if h1 and h2:
            house_match = 1.0 if h1.lower() == h2.lower() else 0.0
        else:
            house_match = 0.5

        # Postal code match
        p1, p2 = s1_rec["postal_code"], tgt_rec["postal_code"]
        if p1 and p2:
            postal_match = 1.0 if p1 == p2 else 0.0
        else:
            postal_match = 0.5

        # Combined tokens
        comb_s1 = s1_rec["name_tokens"] | s1_rec["addr_tokens"]
        comb_tgt = tgt_rec["name_tokens"] | tgt_rec["addr_tokens"]
        comb_jaccard = jaccard_similarity(comb_s1, comb_tgt)

        # Meta indicators
        tgt_id = tgt_rec["entity_id"]
        is_s2 = 1.0 if tgt_id.startswith("S2-") else 0.0
        is_s3 = 1.0 if tgt_id.startswith("S3-") else 0.0
        country_match = 1.0 if s1_rec["country"] == tgt_rec["country"] else 0.0
        reciprocal_rank = 1.0 / max(rank, 1)

        vec = np.array([
            name_exact,
            name_fuzz,
            name_sort,
            name_set,
            name_jaccard,
            name_3g_jaccard,
            name_len_diff,
            base_match,
            suffix_match,
            addr_fuzz,
            addr_sort,
            addr_set,
            addr_jaccard,
            addr_3g_jaccard,
            addr_len_diff,
            house_match,
            postal_match,
            comb_jaccard,
            is_s2,
            is_s3,
            country_match,
            reciprocal_rank,
        ], dtype=np.float32)

        return vec

    def clear_cache(self) -> None:
        """Clear cached parsed entities to free memory."""
        self._cache.clear()
