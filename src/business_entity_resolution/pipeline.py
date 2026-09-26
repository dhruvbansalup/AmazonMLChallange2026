"""
Business Entity Resolution — End-to-End Modular Pipeline
ML Challenge 2026

Orchestrates candidate blocking, pairwise feature extraction, supervised model training
(GBDT, Neural Transformer Cross-Encoder, or Hybrid Ensemble), threshold optimization
for macro F_0.5, and test-set inference generation.
"""

from __future__ import annotations

import gc
import json
import os
import random
from typing import Dict, List, Set, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.business_entity_resolution.blocking.blocker import (
    BlockingIndex,
    CandidateBlocker,
)
from src.business_entity_resolution.models.features import (
    PairwiseFeatureExtractor,
    FEATURE_NAMES,
)
from src.business_entity_resolution.models.matcher import (
    EntityMatcher,
    ThresholdOptimizer,
)
from src.business_entity_resolution.models.transformer_encoder import (
    format_entity_text,
)
from src.business_entity_resolution.models.hybrid_matcher import (
    HybridEntityMatcher,
)
from src.business_entity_resolution.evaluation.metrics import (
    evaluate_predictions,
)


class EntityResolutionPipeline:
    """
    End-to-end modular pipeline for Business Entity Resolution.
    Designed for scalable, reproducible local and Google Colab execution.
    Supports GBDT, Transformer, and Hybrid ensembled matching.
    """

    def __init__(
        self,
        model_type: str = "gbdt",
        top_k_candidates: int = 25,
        n_estimators: int = 250,
        learning_rate: float = 0.05,
        cross_encoder_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        bi_encoder_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        transformer_epochs: int = 2,
        random_state: int = 42,
    ):
        self.model_type = model_type.lower()
        self.top_k_candidates = top_k_candidates
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.cross_encoder_name = cross_encoder_name
        self.bi_encoder_name = bi_encoder_name
        self.transformer_epochs = transformer_epochs
        self.random_state = random_state

        self.blocker: Optional[CandidateBlocker] = None
        self.feature_extractor = PairwiseFeatureExtractor()

        if self.model_type in ["hybrid", "transformer"]:
            self.matcher: Union[EntityMatcher, HybridEntityMatcher] = HybridEntityMatcher(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                cross_encoder_name=self.cross_encoder_name,
                bi_encoder_name=self.bi_encoder_name,
                random_state=self.random_state,
            )
        else:
            self.matcher = EntityMatcher(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )

        self.threshold_optimizer = ThresholdOptimizer()
        self.optimal_threshold: float = 0.65

    def fit(
        self,
        train_s1_df: pd.DataFrame,
        train_s2_df: pd.DataFrame,
        train_s3_df: pd.DataFrame,
        ground_truth_df: pd.DataFrame,
        val_frac: float = 0.15,
        neg_sample_ratio: int = 3,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Train the candidate blocking and supervised matching pipeline.
        """
        random.seed(self.random_state)
        np.random.seed(self.random_state)

        # 1. Parse ground truth into mapping: s1_id -> set of true matched target IDs
        gt_mapping: Dict[str, Set[str]] = {}
        for _, row in ground_truth_df.iterrows():
            s1_id = str(row["source1_entity_id"]).strip()
            raw_matches = row.get("matched_entity_ids", "")
            if pd.isna(raw_matches) or not str(raw_matches).strip():
                gt_mapping[s1_id] = set()
            else:
                matches = {m.strip() for m in str(raw_matches).split(",") if m.strip()}
                gt_mapping[s1_id] = matches

        # Ensure all S1 training entities are in gt_mapping
        for eid in train_s1_df["entity_id"]:
            if eid not in gt_mapping:
                gt_mapping[eid] = set()

        # 2. Split Source 1 into Train and Validation sets
        all_s1_ids = list(train_s1_df["entity_id"].unique())
        random.shuffle(all_s1_ids)
        val_size = int(len(all_s1_ids) * val_frac)
        val_s1_ids = set(all_s1_ids[:val_size])
        train_s1_ids = set(all_s1_ids[val_size:])

        train_s1_sub = train_s1_df[train_s1_df["entity_id"].isin(train_s1_ids)].copy()
        val_s1_sub = train_s1_df[train_s1_df["entity_id"].isin(val_s1_ids)].copy()

        if verbose:
            print(
                f"[Pipeline] S1 Split: {len(train_s1_sub):,} train entities, "
                f"{len(val_s1_sub):,} validation entities."
            )

        # 3. Build Blocking Index on S2 + S3
        if verbose:
            print("[Pipeline] Building Blocking Index on Target Sources (S2 + S3)...")
        index = BlockingIndex()
        index.build([train_s2_df, train_s3_df], verbose=verbose)
        self.blocker = CandidateBlocker(index, top_k=self.top_k_candidates)

        # 4. Generate candidates for training set to build feature dataset
        if verbose:
            print("[Pipeline] Generating candidates for training pairs...")
        train_cands = self.blocker.generate_candidates(train_s1_sub, verbose=verbose)

        # Cache targets for fast feature lookup
        target_dict: Dict[str, Tuple[str, str, str]] = {}
        for df in (train_s2_df, train_s3_df):
            for row in df.itertuples(index=False):
                tid = getattr(row, "entity_id")
                name = getattr(row, "business_name")
                addr = getattr(row, "business_address")
                ctry = getattr(row, "country")
                target_dict[tid] = (str(name), str(addr), str(ctry))

        # 5. Extract training features (positive + sampled negatives)
        X_train_list: List[np.ndarray] = []
        y_train_list: List[int] = []
        train_pair_texts: List[Tuple[str, str]] = []

        if verbose:
            print("[Pipeline] Extracting pairwise features for training...")
            iter_train = tqdm(train_s1_sub.itertuples(index=False), total=len(train_s1_sub))
        else:
            iter_train = train_s1_sub.itertuples(index=False)

        for row in iter_train:
            s1_id = getattr(row, "entity_id")
            s1_name = getattr(row, "business_name")
            s1_addr = getattr(row, "business_address")
            s1_ctry = getattr(row, "country")

            s1_parsed = self.feature_extractor.parse_entity(
                s1_id, str(s1_name), str(s1_addr), str(s1_ctry)
            )
            s1_text = format_entity_text(s1_name, s1_addr, s1_ctry)

            true_targets = gt_mapping.get(s1_id, set())
            candidate_list = train_cands.get(s1_id, [])

            # True positive candidates
            pos_targets = [tid for tid in candidate_list if tid in true_targets]
            # Negative candidates
            neg_targets = [tid for tid in candidate_list if tid not in true_targets]

            # Sample negatives to balance dataset
            n_pos = len(pos_targets)
            sample_neg_count = max(n_pos * neg_sample_ratio, 2)
            if len(neg_targets) > sample_neg_count:
                sampled_negs = random.sample(neg_targets, sample_neg_count)
            else:
                sampled_negs = neg_targets

            # Extract positive pairs
            for pos_id in pos_targets:
                if pos_id in target_dict:
                    t_name, t_addr, t_ctry = target_dict[pos_id]
                    t_parsed = self.feature_extractor.parse_entity(
                        pos_id, t_name, t_addr, t_ctry
                    )
                    rank = candidate_list.index(pos_id) + 1 if pos_id in candidate_list else 10
                    feat = self.feature_extractor.compute_features(s1_parsed, t_parsed, rank=rank)
                    X_train_list.append(feat)
                    y_train_list.append(1)
                    if self.model_type in ["hybrid", "transformer"]:
                        t_text = format_entity_text(t_name, t_addr, t_ctry)
                        train_pair_texts.append((s1_text, t_text))

            # Extract negative pairs
            for neg_id in sampled_negs:
                if neg_id in target_dict:
                    t_name, t_addr, t_ctry = target_dict[neg_id]
                    t_parsed = self.feature_extractor.parse_entity(
                        neg_id, t_name, t_addr, t_ctry
                    )
                    rank = candidate_list.index(neg_id) + 1 if neg_id in candidate_list else 10
                    feat = self.feature_extractor.compute_features(s1_parsed, t_parsed, rank=rank)
                    X_train_list.append(feat)
                    y_train_list.append(0)
                    if self.model_type in ["hybrid", "transformer"]:
                        t_text = format_entity_text(t_name, t_addr, t_ctry)
                        train_pair_texts.append((s1_text, t_text))

        X_train = np.array(X_train_list, dtype=np.float32)
        y_train = np.array(y_train_list, dtype=np.int32)

        if verbose:
            n_pos = int(np.sum(y_train == 1))
            n_neg = int(np.sum(y_train == 0))
            print(f"[Pipeline] Training feature matrix: {X_train.shape} (Positives: {n_pos:,}, Negatives: {n_neg:,})")

        # 6. Fit Supervised Model (GBDT or Hybrid)
        if verbose:
            print(f"[Pipeline] Fitting Matcher ({self.model_type.upper()})...")

        if self.model_type in ["hybrid", "transformer"]:
            self.matcher.fit(
                X_train,
                train_pair_texts,
                y_train,
                epochs=self.transformer_epochs,
                verbose=verbose,
            )
        else:
            self.matcher.fit(X_train, y_train)

        # 7. Validation: Generate candidates, compute probabilities, and optimize threshold
        if verbose:
            print("[Pipeline] Running validation & threshold tuning on held-out split...")
        val_cands = self.blocker.generate_candidates(val_s1_sub, verbose=verbose)

        val_predictions: Dict[str, List[Tuple[str, float]]] = {}
        val_gt_subset = {eid: gt_mapping[eid] for eid in val_s1_ids}

        # Check blocking recall on validation set
        total_val_links = sum(len(ts) for ts in val_gt_subset.values())
        recalled_val_links = sum(
            len(val_gt_subset[eid] & set(val_cands.get(eid, []))) for eid in val_gt_subset
        )
        blocking_recall = (
            recalled_val_links / total_val_links if total_val_links > 0 else 1.0
        )
        if verbose:
            print(
                f"[Pipeline] Validation Blocking Recall Ceiling: {blocking_recall * 100:.2f}% "
                f"({recalled_val_links:,} / {total_val_links:,} links recalled)"
            )

        # Score validation candidates
        for row in val_s1_sub.itertuples(index=False):
            s1_id = getattr(row, "entity_id")
            s1_name = getattr(row, "business_name")
            s1_addr = getattr(row, "business_address")
            s1_ctry = getattr(row, "country")

            s1_parsed = self.feature_extractor.parse_entity(
                s1_id, str(s1_name), str(s1_addr), str(s1_ctry)
            )
            s1_text = format_entity_text(s1_name, s1_addr, s1_ctry)
            cands = val_cands.get(s1_id, [])
            cand_probs: List[Tuple[str, float]] = []

            if cands:
                cand_feats: List[np.ndarray] = []
                cand_texts: List[Tuple[str, str]] = []
                valid_cands: List[str] = []
                for rank, cid in enumerate(cands, start=1):
                    if cid in target_dict:
                        t_name, t_addr, t_ctry = target_dict[cid]
                        t_parsed = self.feature_extractor.parse_entity(
                            cid, t_name, t_addr, t_ctry
                        )
                        feat = self.feature_extractor.compute_features(
                            s1_parsed, t_parsed, rank=rank
                        )
                        cand_feats.append(feat)
                        valid_cands.append(cid)
                        if self.model_type in ["hybrid", "transformer"]:
                            t_text = format_entity_text(t_name, t_addr, t_ctry)
                            cand_texts.append((s1_text, t_text))

                if cand_feats:
                    X_cands = np.array(cand_feats, dtype=np.float32)
                    if self.model_type in ["hybrid", "transformer"]:
                        probs = self.matcher.predict_proba(X_cands, cand_texts)
                    else:
                        probs = self.matcher.predict_proba(X_cands)
                    cand_probs = list(zip(valid_cands, probs))

            val_predictions[s1_id] = cand_probs

        # 8. Optimize threshold for Macro F_0.5
        best_tau, best_eval = self.threshold_optimizer.optimize(
            val_predictions, val_gt_subset, verbose=verbose
        )
        self.optimal_threshold = best_tau
        self.matcher.optimal_threshold = best_tau

        return {
            "model_type": self.model_type,
            "optimal_threshold": best_tau,
            "blocking_recall": blocking_recall,
            "validation_metrics": best_eval,
            "training_samples": len(X_train),
        }

    def predict(
        self,
        test_s1_df: pd.DataFrame,
        test_s2_df: pd.DataFrame,
        test_s3_df: pd.DataFrame,
        output_dir: str = "output",
        matching_filename: str = "matching_results.tsv",
        candidate_filename: str = "candidate_pairs.tsv",
        verbose: bool = True,
    ) -> Tuple[str, str]:
        """
        Run inference on test set and write candidate_pairs.tsv and matching_results.tsv.
        """
        os.makedirs(output_dir, exist_ok=True)
        matching_path = os.path.join(output_dir, matching_filename)
        candidate_path = os.path.join(output_dir, candidate_filename)

        if verbose:
            print(f"[Pipeline] Building Test Index on S2 ({len(test_s2_df):,}) and S3 ({len(test_s3_df):,})...")

        test_index = BlockingIndex()
        test_index.build([test_s2_df, test_s3_df], verbose=verbose)
        test_blocker = CandidateBlocker(test_index, top_k=self.top_k_candidates)

        # Fast target lookup
        test_targets: Dict[str, Tuple[str, str, str]] = {}
        for df in (test_s2_df, test_s3_df):
            for row in df.itertuples(index=False):
                tid = getattr(row, "entity_id")
                name = getattr(row, "business_name")
                addr = getattr(row, "business_address")
                ctry = getattr(row, "country")
                test_targets[tid] = (str(name), str(addr), str(ctry))

        # Open candidate and matching output files
        if verbose:
            print(f"[Pipeline] Generating predictions for {len(test_s1_df):,} test entities...")

        with open(candidate_path, "w", encoding="utf-8") as f_cand, \
             open(matching_path, "w", encoding="utf-8") as f_match:

            # Write TSV headers
            f_cand.write("source1_entity_id\tcandidate_entity_ids\n")
            f_match.write("source1_entity_id\tmatched_entity_ids\n")

            total = len(test_s1_df)
            iterator = test_s1_df.itertuples(index=False)
            if verbose:
                iterator = tqdm(iterator, total=total, desc="Inference")

            for row in iterator:
                s1_id = getattr(row, "entity_id")
                s1_name = getattr(row, "business_name")
                s1_addr = getattr(row, "business_address")
                s1_ctry = getattr(row, "country")

                # Retrieve candidates
                cand_tuples = test_blocker.get_candidates_for_entity(
                    s1_id, str(s1_name), str(s1_addr), str(s1_ctry)
                )
                cands = [cid for cid, _ in cand_tuples]

                # Write candidate row (empty if no candidates)
                cand_str = ",".join(cands)
                f_cand.write(f"{s1_id}\t{cand_str}\n")

                matched_ids: List[str] = []

                if cands:
                    s1_parsed = self.feature_extractor.parse_entity(
                        s1_id, str(s1_name), str(s1_addr), str(s1_ctry)
                    )
                    s1_text = format_entity_text(s1_name, s1_addr, s1_ctry)

                    cand_feats: List[np.ndarray] = []
                    cand_texts: List[Tuple[str, str]] = []
                    valid_cands: List[str] = []

                    for rank, cid in enumerate(cands, start=1):
                        if cid in test_targets:
                            t_name, t_addr, t_ctry = test_targets[cid]
                            t_parsed = self.feature_extractor.parse_entity(
                                cid, t_name, t_addr, t_ctry
                            )
                            feat = self.feature_extractor.compute_features(
                                s1_parsed, t_parsed, rank=rank
                            )
                            cand_feats.append(feat)
                            valid_cands.append(cid)
                            if self.model_type in ["hybrid", "transformer"]:
                                t_text = format_entity_text(t_name, t_addr, t_ctry)
                                cand_texts.append((s1_text, t_text))

                    if cand_feats:
                        X_cands = np.array(cand_feats, dtype=np.float32)
                        if self.model_type in ["hybrid", "transformer"]:
                            probs = self.matcher.predict_proba(X_cands, cand_texts)
                        else:
                            probs = self.matcher.predict_proba(X_cands)

                        for cid, p in zip(valid_cands, probs):
                            if p >= self.optimal_threshold:
                                matched_ids.append(cid)

                # Write matching row (empty string if singleton / no matches)
                match_str = ",".join(matched_ids)
                f_match.write(f"{s1_id}\t{match_str}\n")

        if verbose:
            print(f"[Pipeline] Generated {candidate_path} and {matching_path} successfully.")

        return matching_path, candidate_path

    def save(self, filepath: str) -> None:
        """Save the pipeline model and parameters to disk."""
        import joblib
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "model_type": self.model_type,
            "optimal_threshold": self.optimal_threshold,
            "top_k_candidates": self.top_k_candidates,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "cross_encoder_name": self.cross_encoder_name,
            "bi_encoder_name": self.bi_encoder_name,
            "transformer_epochs": self.transformer_epochs,
            "random_state": self.random_state,
        }

        if self.model_type in ["hybrid", "transformer"]:
            data["gbdt_model"] = self.matcher.gbdt_matcher.model
            data["gbdt_weight"] = self.matcher.gbdt_weight
            data["transformer_weight"] = self.matcher.transformer_weight
        else:
            data["gbdt_model"] = self.matcher.model

        joblib.dump(data, filepath)

    @classmethod
    def load(cls, filepath: str, device: Optional[str] = None) -> "EntityResolutionPipeline":
        """Load trained pipeline model and parameters from disk."""
        import joblib
        data = joblib.load(filepath)
        model_type = data.get("model_type", "gbdt")
        pipeline = cls(
            model_type=model_type,
            top_k_candidates=data.get("top_k_candidates", 25),
            n_estimators=data.get("n_estimators", 250),
            learning_rate=data.get("learning_rate", 0.05),
            cross_encoder_name=data.get("cross_encoder_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            bi_encoder_name=data.get("bi_encoder_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
            transformer_epochs=data.get("transformer_epochs", 2),
            random_state=data.get("random_state", 42),
        )

        pipeline.optimal_threshold = data.get("optimal_threshold", 0.65)
        if model_type in ["hybrid", "transformer"]:
            pipeline.matcher.gbdt_matcher.model = data["gbdt_model"]
            pipeline.matcher.gbdt_weight = data.get("gbdt_weight", 0.55)
            pipeline.matcher.transformer_weight = data.get("transformer_weight", 0.45)
            pipeline.matcher.optimal_threshold = pipeline.optimal_threshold
            pipeline.matcher.device = device
            pipeline.matcher._init_transformers()
        else:
            pipeline.matcher.model = data["gbdt_model"]
            pipeline.matcher.threshold = pipeline.optimal_threshold

        return pipeline
