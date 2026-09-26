"""
Evaluation package for Business Entity Resolution.
"""

from .metrics import compute_entity_metrics, evaluate_predictions

__all__ = ["compute_entity_metrics", "evaluate_predictions"]
