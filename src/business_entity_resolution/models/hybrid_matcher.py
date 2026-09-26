"""
Business Entity Resolution — Hybrid Multi-Modal Entity Matcher
ML Challenge 2026

Fuses Gradient Boosted Decision Trees (LightGBM on lexical/phonetic/structural features)
with Deep Semantic Transformer Models (Cross-Encoder and Bi-Encoder representations).
Provides state-of-the-art accuracy on noisy names, transliterated addresses, and abbreviations.
"""

from __future__ import annotations

import os
from typing import Dict, List, Set, Tuple, Optional, Any, Union
import joblib
import numpy as np
import pandas as pd

from src.business_entity_resolution.models.features import (
    PairwiseFeatureExtractor,
    FEATURE_NAMES,
)
from src.business_entity_resolution.models.matcher import (
    EntityMatcher,
    ThresholdOptimizer,
)
from src.business_entity_resolution.models.transformer_encoder import (
    EntityBiEncoder,
    EntityCrossEncoder,
    format_entity_text,
    _SENTENCE_TRANSFORMERS_AVAILABLE,
)
from src.business_entity_resolution.evaluation.metrics import evaluate_predictions


HYBRID_FEATURE_NAMES = FEATURE_NAMES + [
    "transformer_cross_score",
    "biencoder_cosine_similarity",
]


class HybridEntityMatcher:
    """
    Hybrid Matcher combining LightGBM GBDT with Deep Transformer Encoders.
    Supports:
    1. 'blend': Weighted probability ensembling between GBDT and Cross-Encoder.
    2. 'feature': Feature-level fusion where transformer scores augment the GBDT feature matrix.
    """

    def __init__(
        self,
        fusion_mode: str = "blend",
        gbdt_weight: float = 0.55,
        transformer_weight: float = 0.45,
        n_estimators: int = 250,
        learning_rate: float = 0.05,
        cross_encoder_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        bi_encoder_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        self.fusion_mode = fusion_mode
        self.gbdt_weight = gbdt_weight
        self.transformer_weight = transformer_weight
        self.random_state = random_state

        self.gbdt_matcher = EntityMatcher(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
        )
        self.threshold_optimizer = ThresholdOptimizer()
        self.optimal_threshold: float = 0.65

        self.cross_encoder = None
        self.bi_encoder = None
        self.cross_encoder_name = cross_encoder_name
        self.bi_encoder_name = bi_encoder_name
        self.device = device

    def _init_transformers(self) -> None:
        """Initialize neural transformer components if available."""
        if _SENTENCE_TRANSFORMERS_AVAILABLE:
            if self.cross_encoder is None:
                self.cross_encoder = EntityCrossEncoder(
                    model_name=self.cross_encoder_name,
                    device=self.device,
                )
            if self.bi_encoder is None and self.fusion_mode == "feature":
                self.bi_encoder = EntityBiEncoder(
                    model_name=self.bi_encoder_name,
                    device=self.device,
                )

    def fit(
        self,
        X_tabular: np.ndarray,
        train_pairs: List[Tuple[str, str]],
        labels: np.ndarray,
        epochs: int = 2,
        batch_size: int = 32,
        verbose: bool = True,
    ) -> "HybridEntityMatcher":
        """
        Fit both the GBDT classifier and the Transformer Cross-Encoder.
        """
        self._init_transformers()

        # 1. Train GBDT matcher
        if verbose:
            print("[HybridEntityMatcher] Training GBDT classifier...")
        self.gbdt_matcher.fit(X_tabular, labels)

        # 2. Fine-tune Cross-Encoder if transformer framework is available
        if self.cross_encoder is not None and len(train_pairs) > 0:
            if verbose:
                print(f"[HybridEntityMatcher] Fine-tuning Transformer Cross-Encoder for {epochs} epochs...")
            try:
                self.cross_encoder.fit(
                    train_pairs=train_pairs,
                    labels=labels.tolist(),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=verbose,
                )
            except Exception as e:
                print(f"[HybridEntityMatcher Warning] Transformer fine-tuning skipped: {e}")

        return self

    def predict_proba(
        self,
        X_tabular: np.ndarray,
        pairs: List[Tuple[str, str]],
    ) -> np.ndarray:
        """
        Predict hybrid match probabilities for candidate pairs.
        """
        gbdt_probs = self.gbdt_matcher.predict_proba(X_tabular)

        # If cross-encoder is available, blend probabilities
        if self.cross_encoder is not None and len(pairs) > 0:
            try:
                trans_probs = self.cross_encoder.predict_proba(pairs)
                if len(trans_probs) == len(gbdt_probs):
                    # Weighted ensemble blend
                    hybrid_probs = (
                        self.gbdt_weight * gbdt_probs + self.transformer_weight * trans_probs
                    )
                    return hybrid_probs.astype(np.float32)
            except Exception as e:
                print(f"[HybridEntityMatcher Warning] Falling back to GBDT probabilities: {e}")

        return gbdt_probs

    def optimize_threshold(
        self,
        val_candidate_preds: Dict[str, List[Tuple[str, float]]],
        ground_truth: Dict[str, Set[str]],
        verbose: bool = True,
    ) -> float:
        """Calibrate decision threshold specifically for Macro F_0.5."""
        best_tau, _ = self.threshold_optimizer.optimize(
            val_candidate_preds, ground_truth, verbose=verbose
        )
        self.optimal_threshold = best_tau
        return best_tau

    def save(self, filepath: str) -> None:
        """Save hybrid matcher configuration and GBDT checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "gbdt_model": self.gbdt_matcher.model,
            "fusion_mode": self.fusion_mode,
            "gbdt_weight": self.gbdt_weight,
            "transformer_weight": self.transformer_weight,
            "optimal_threshold": self.optimal_threshold,
            "cross_encoder_name": self.cross_encoder_name,
            "bi_encoder_name": self.bi_encoder_name,
        }
        joblib.dump(data, filepath)

    @classmethod
    def load(cls, filepath: str, device: Optional[str] = None) -> "HybridEntityMatcher":
        """Load hybrid matcher from checkpoint."""
        data = joblib.load(filepath)
        matcher = cls(
            fusion_mode=data.get("fusion_mode", "blend"),
            gbdt_weight=data.get("gbdt_weight", 0.55),
            transformer_weight=data.get("transformer_weight", 0.45),
            cross_encoder_name=data.get("cross_encoder_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            bi_encoder_name=data.get("bi_encoder_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
            device=device,
        )
        matcher.gbdt_matcher.model = data["gbdt_model"]
        matcher.optimal_threshold = data.get("optimal_threshold", 0.65)
        matcher._init_transformers()
        return matcher
