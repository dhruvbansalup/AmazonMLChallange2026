"""
Business Entity Resolution — Candidate Blocking & Indexing Engine
ML Challenge 2026

High-throughput, memory-efficient multi-index candidate blocker.
Generates candidate pairs between Source 1 and Sources 2 & 3:
1. Strict Country Partitioning (US, India, France, and any unseen open-set countries)
2. Inverted Indexing over rare Name Tokens & Character 3-grams
3. Address Token & Postal Code Exact Matching
4. Fast Candidate Scoring & Top-K Pruning to guarantee bounded candidate size and high recall.
"""

from __future__ import annotations

import gc
import re
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Optional, Iterable, Generator
import pandas as pd
from tqdm import tqdm

from src.business_entity_resolution.preprocessing.normalize import (
    EntityNormalizer,
    clean_text,
    tokenize,
    get_char_ngrams,
    ALL_LEGAL_SUFFIXES,
)


# High-frequency generic business tokens to exclude from inverted index keys
STOP_BUSINESS_TOKENS: Set[str] = {
    "the", "and", "of", "in", "for", "on", "at", "to", "a", "an",
    "inc", "incorporated", "llc", "corp", "corporation", "co", "company",
    "ltd", "limited", "pvt", "private", "llp", "sa", "sas", "sarl", "sasu",
    "enterprises", "services", "industries", "associates", "sons", "solutions",
    "technologies", "infotech", "group", "holdings", "management", "international",
    "global", "center", "centre", "firm", "agency", "trading", "enterprise"
}


@dataclass
class CandidatePair:
    source1_id: str
    target_id: str
    blocking_score: float
    blocking_rank: int


def _default_inner_dict():
    return defaultdict(list)


class BlockingIndex:
    """
    Inverted index partitioned by country for Source 2 and Source 3 target records.
    """

    def __init__(
        self,
        max_token_frequency: int = 8000,
        min_token_len: int = 3,
        use_char_ngrams: bool = True,
    ):
        self.max_token_frequency = max_token_frequency
        self.min_token_len = min_token_len
        self.use_char_ngrams = use_char_ngrams

        # Partitioned by country: country -> token -> list of target_ids
        self.token_index: Dict[str, Dict[str, List[str]]] = defaultdict(_default_inner_dict)
        # Fast metadata storage for targets: target_id -> (clean_name, clean_address, country)
        self.target_meta: Dict[str, Tuple[str, str, str]] = {}
        # Postal code index: country -> postal_code -> list of target_ids
        self.postal_index: Dict[str, Dict[str, List[str]]] = defaultdict(_default_inner_dict)

    def build(
        self,
        target_dfs: List[pd.DataFrame],
        normalizer: Optional[EntityNormalizer] = None,
        verbose: bool = True,
    ) -> None:
        """
        Build the inverted index from target dataframes (Source 2 and Source 3).
        """
        if normalizer is None:
            normalizer = EntityNormalizer()

        # Step 1: Count token frequencies per country to filter ubiquitous terms
        country_token_counts: Dict[str, Counter] = defaultdict(Counter)

        iterator = target_dfs
        if verbose:
            print("[BlockingIndex] Scanning target data to compute token frequencies...")

        for df in iterator:
            for _, row in df.iterrows():
                country = str(row.get("country", "")).strip().upper()
                name = str(row.get("business_name", ""))
                clean_name = clean_text(name)
                tokens = tokenize(clean_name)
                for t in set(tokens):
                    if len(t) >= self.min_token_len and t not in STOP_BUSINESS_TOKENS:
                        country_token_counts[country][t] += 1

        # Step 2: Populate inverted index with tokens below max_token_frequency
        if verbose:
            print("[BlockingIndex] Indexing target records into country-partitioned inverted indices...")

        for df in iterator:
            for _, row in df.iterrows():
                target_id = str(row.get("entity_id", "")).strip()
                country = str(row.get("country", "")).strip().upper()
                name = str(row.get("business_name", ""))
                addr = str(row.get("business_address", ""))

                clean_name = clean_text(name)
                clean_addr = clean_text(addr)
                self.target_meta[target_id] = (clean_name, clean_addr, country)

                # Index tokens
                tokens = tokenize(clean_name)
                for t in set(tokens):
                    if len(t) >= self.min_token_len and t not in STOP_BUSINESS_TOKENS:
                        if country_token_counts[country][t] <= self.max_token_frequency:
                            self.token_index[country][t].append(target_id)

                # Index postal code if present
                norm_addr = normalizer.normalize_address(addr, country=country)
                if norm_addr.postal_code:
                    self.postal_index[country][norm_addr.postal_code].append(target_id)

                # Index selective character 3-grams for short or unique names
                if self.use_char_ngrams and len(clean_name) <= 20:
                    ngrams = get_char_ngrams(clean_name, n=3)
                    for ng in set(ngrams):
                        # Use prefix to distinguish ngram keys from word tokens
                        key = f"#3g_{ng}"
                        if len(self.token_index[country][key]) < 200:
                            self.token_index[country][key].append(target_id)

        if verbose:
            total_targets = len(self.target_meta)
            print(f"[BlockingIndex] Successfully indexed {total_targets:,} target records across {len(self.token_index)} countries.")


class CandidateBlocker:
    """
    Candidate blocker that retrieves top-K candidate target records for each Source 1 query.
    """

    def __init__(
        self,
        index: BlockingIndex,
        top_k: int = 25,
        min_shared_tokens: int = 1,
    ):
        self.index = index
        self.top_k = top_k
        self.min_shared_tokens = min_shared_tokens
        self.normalizer = EntityNormalizer()

    def get_candidates_for_entity(
        self,
        s1_id: str,
        name: str,
        address: str,
        country: str,
    ) -> List[Tuple[str, float]]:
        """
        Retrieve candidates for a single Source 1 entity.
        Returns list of (target_id, score) sorted in descending score order.
        """
        country = country.strip().upper()
        clean_name = clean_text(name)
        clean_addr = clean_text(address)

        token_idx = self.index.token_index.get(country, {})
        scores: Dict[str, float] = defaultdict(float)

        tokens = tokenize(clean_name)
        query_tokens = [
            t for t in set(tokens)
            if len(t) >= self.index.min_token_len and t not in STOP_BUSINESS_TOKENS
        ]

        # 1. Match on rare name tokens
        for t in query_tokens:
            posting_list = token_idx.get(t)
            if posting_list:
                # IDF weighting: rarer tokens contribute higher score
                weight = 1.0 + (500.0 / (len(posting_list) + 10.0))
                for target_id in posting_list:
                    scores[target_id] += weight

        # 2. Match on character 3-grams for short or distinctive names
        if self.index.use_char_ngrams and len(clean_name) <= 20:
            ngrams = get_char_ngrams(clean_name, n=3)
            for ng in set(ngrams):
                posting_list = token_idx.get(f"#3g_{ng}")
                if posting_list:
                    for target_id in posting_list:
                        scores[target_id] += 0.25

        # 3. Match on exact postal code
        norm_addr = self.normalizer.normalize_address(address, country=country)
        if norm_addr.postal_code:
            postal_postings = self.index.postal_index.get(country, {}).get(norm_addr.postal_code, [])
            if len(postal_postings) < 1000:
                for target_id in postal_postings:
                    # Postal code match is an auxiliary boost
                    if target_id in scores:
                        scores[target_id] += 1.5

        if not scores:
            return []

        # Sort candidate scores descending and return top_k
        top_candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:self.top_k]
        return top_candidates

    def generate_candidates(
        self,
        s1_df: pd.DataFrame,
        batch_size: int = 50000,
        verbose: bool = True,
    ) -> Dict[str, List[str]]:
        """
        Generate candidate target IDs for all Source 1 records in dataframe.
        Returns: {s1_id: [candidate_target_id, ...]}
        """
        candidate_dict: Dict[str, List[str]] = {}
        total = len(s1_df)

        iterator = s1_df.itertuples(index=False)
        if verbose:
            print(f"[CandidateBlocker] Generating candidate pairs for {total:,} Source 1 entities...")
            iterator = tqdm(iterator, total=total, desc="Blocking Candidates")

        for row in iterator:
            s1_id = getattr(row, "entity_id")
            name = getattr(row, "business_name")
            addr = getattr(row, "business_address")
            country = getattr(row, "country")

            cand_tuples = self.get_candidates_for_entity(s1_id, name, addr, country)
            candidate_dict[s1_id] = [cid for cid, _ in cand_tuples]

        return candidate_dict

    def export_candidate_pairs_tsv(
        self,
        candidates: Dict[str, List[str]],
        output_path: str,
        verbose: bool = True,
    ) -> None:
        """
        Export candidate pairs to candidate_pairs.tsv in required competition format.
        Header: source1_entity_id\\tcandidate_entity_ids
        """
        if verbose:
            print(f"[CandidateBlocker] Writing candidates to {output_path}...")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("source1_entity_id\tcandidate_entity_ids\n")
            for s1_id, cands in candidates.items():
                cand_str = ",".join(cands)
                f.write(f"{s1_id}\t{cand_str}\n")

        if verbose:
            print(f"[CandidateBlocker] Successfully wrote candidate pairs to {output_path}.")
