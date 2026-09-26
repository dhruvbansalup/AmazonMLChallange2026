"""
Business Entity Resolution — Supervised Matcher & Threshold Optimizer
ML Challenge 2026

Supervised pairwise matching model (LightGBM) and macro F_0.5 threshold optimizer.
Calibrates precision-weighted thresholding to prevent false positive penalties
and correctly identify singleton entities.
"""

from __future__ import annotations

import os
from typing import Dict, List, Set, Tuple, Optional, Any, Union
import joblib
import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMClassifier
    _HAS_LIGHTGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier as LGBMClassifier
    _HAS_LIGHTGBM = False

from src.business_entity_resolution.models.features import FEATURE_NAMES
from src.business_entity_resolution.evaluation.metrics import (
    evaluate_predictions,
    compute_entity_metrics,
)


class EntityMatcher:
    """
    Supervised pairwise matching classifier for entity resolution candidates.
    """

    def __init__(
        self,
        n_estimators: int = 250,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        num_leaves: int = 31,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.random_state = random_state
        self.threshold: float = 0.65  # Default threshold tuned for precision-heavy F_0.5

        if _HAS_LIGHTGBM:
            self.model = LGBMClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                num_leaves=self.num_leaves,
                random_state=self.random_state,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            self.model = LGBMClassifier(
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EntityMatcher":
        """Fit the classifier on training pairwise features and labels."""
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict match probabilities for candidate pairs."""
        if len(X) == 0:
            return np.empty((0, 2), dtype=np.float32)
        return self.model.predict_proba(X)[:, 1]

    def save(self, filepath: str) -> None:
        """Save the trained model and parameters to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "threshold": self.threshold,
                "feature_names": FEATURE_NAMES,
            },
            filepath,
        )

    @classmethod
    def load(cls, filepath: str) -> "EntityMatcher":
        """Load trained model and parameters from disk."""
        data = joblib.load(filepath)
        matcher = cls()
        matcher.model = data["model"]
        matcher.threshold = data.get("threshold", 0.65)
        return matcher


class ThresholdOptimizer:
    """
    Optimizes decision threshold specifically for the competition macro F_0.5 metric.
    """

    def __init__(
        self,
        threshold_range: Tuple[float, float] = (0.35, 0.95),
        steps: int = 25,
    ):
        self.threshold_range = threshold_range
        self.steps = steps

    def optimize(
        self,
        candidate_predictions: Dict[str, List[Tuple[str, float]]],
        ground_truth: Dict[str, Set[str]],
        verbose: bool = True,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Find the threshold tau that maximizes macro F_0.5 on validation data.

        Args:
            candidate_predictions: {s1_id: [(target_id, proba), ...]}
            ground_truth: {s1_id: {target_id, ...}} (empty set for singletons)

        Returns:
            (best_threshold, best_metrics_dict)
        """
        thresholds = np.linspace(
            self.threshold_range[0], self.threshold_range[1], self.steps
        )
        best_tau = 0.65
        best_f05 = -1.0
        best_eval: Dict[str, Any] = {}

        if verbose:
            print("[ThresholdOptimizer] Searching for optimal decision threshold...")

        for tau in thresholds:
            # Build prediction dictionary under threshold tau
            pred_dict: Dict[str, List[str]] = {}
            for s1_id in ground_truth.keys():
                candidates = candidate_predictions.get(s1_id, [])
                # Select target IDs whose predicted probability exceeds tau
                matches = [tgt_id for tgt_id, prob in candidates if prob >= tau]
                pred_dict[s1_id] = matches

            # Evaluate competition macro F_0.5
            eval_result = evaluate_predictions(pred_dict, ground_truth)
            macro_f05 = eval_result["macro_f05"]

            if verbose:
                print(
                    f"  Threshold {tau:.3f} -> Macro F_0.5: {macro_f05:.4f} "
                    f"(Prec: {eval_result['macro_precision']:.4f}, Rec: {eval_result['macro_recall']:.4f}, "
                    f"Singleton Acc: {eval_result['singleton_accuracy']:.4f})"
                )

            if macro_f05 > best_f05:
                best_f05 = macro_f05
                best_tau = float(tau)
                best_eval = eval_result

        if verbose:
            print(
                f"[ThresholdOptimizer] Optimal Threshold: {best_tau:.3f} "
                f"achieving Best Macro F_0.5: {best_f05:.4f}"
            )

        return best_tau, best_eval
