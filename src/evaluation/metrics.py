"""
Business Entity Resolution — Official Evaluation Metrics
ML Challenge 2026

Calculates macro-averaged F_0.5 score as specified in the challenge instructions:
- F_0.5 = (1.25 * Precision * Recall) / (0.25 * Precision + Recall)
- Macro-averaged over ALL Source 1 entities in evaluation split
- Singletons (entities with no true matches) score 1.0 if empty list is predicted, 0.0 otherwise
"""

from __future__ import annotations

from typing import Dict, Set, Tuple, Any, List, Union, Iterable


def compute_entity_metrics(
    pred_ids: Set[str],
    true_ids: Set[str]
) -> Tuple[float, float, float]:
    """
    Compute Precision, Recall, and F_0.5 for a single Source 1 entity.

    Edge cases per problem statement:
    - If true_ids is empty (singleton):
        - if pred_ids is empty: F_0.5 = 1.0, precision = 1.0, recall = 1.0
        - if pred_ids is non-empty: F_0.5 = 0.0, precision = 0.0, recall = 0.0
    - If true_ids is non-empty:
        - if pred_ids is empty: F_0.5 = 0.0, precision = 0.0, recall = 0.0
        - if pred_ids is non-empty:
            tp = len(pred_ids & true_ids)
            precision = tp / len(pred_ids)
            recall = tp / len(true_ids)
            denominator = 0.25 * precision + recall
            f05 = (1.25 * precision * recall) / denominator if denominator > 0 else 0.0
    """
    is_true_singleton = len(true_ids) == 0
    is_pred_singleton = len(pred_ids) == 0

    if is_true_singleton:
        if is_pred_singleton:
            return 1.0, 1.0, 1.0
        else:
            return 0.0, 0.0, 0.0

    # Non-singleton true entity
    if is_pred_singleton:
        return 0.0, 0.0, 0.0

    tp = len(pred_ids & true_ids)
    if tp == 0:
        return 0.0, 0.0, 0.0

    precision = tp / len(pred_ids)
    recall = tp / len(true_ids)
    denominator = 0.25 * precision + recall

    if denominator <= 0:
        return precision, recall, 0.0

    f05 = (1.25 * precision * recall) / denominator
    return precision, recall, f05


def evaluate_predictions(
    predictions: Dict[str, Union[Set[str], List[str], Iterable[str]]],
    ground_truth: Dict[str, Union[Set[str], List[str], Iterable[str]]],
    candidate_pairs: Union[Dict[str, Set[str]], None] = None,
) -> Dict[str, Any]:
    """
    Evaluate predicted entity matches against ground truth for all Source 1 entities.

    Args:
        predictions: dict mapping s1_id -> set/list of predicted target IDs
        ground_truth: dict mapping s1_id -> set/list of ground truth target IDs
        candidate_pairs: optional dict mapping s1_id -> set/list of candidate IDs from blocking

    Returns:
        Dictionary containing:
        - macro_f05: macro-averaged F_0.5 score
        - macro_precision: average per-entity precision
        - macro_recall: average per-entity recall
        - singleton_accuracy: fraction of singletons correctly identified
        - total_entities: count of evaluated S1 entities
        - total_singletons: count of true singletons
        - correct_singletons: count of correctly predicted singletons
        - false_positives: total false positive links
        - false_negatives: total false negative links
        - true_positives: total true positive links
        - global_precision: micro precision across all pairs
        - global_recall: micro recall across all pairs
        - global_f05: micro F_0.5 across all pairs
        - blocking_failures: count of true targets missing from candidates (if candidates given)
        - blocking_recall: recall ceiling of candidate stage (if candidates given)
    """
    all_s1_ids = list(ground_truth.keys())
    n_entities = len(all_s1_ids)

    if n_entities == 0:
        return {
            "macro_f05": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "total_entities": 0,
        }

    sum_f05 = 0.0
    sum_prec = 0.0
    sum_rec = 0.0

    total_singletons = 0
    correct_singletons = 0
    false_merge_singletons = 0

    global_tp = 0
    global_fp = 0
    global_fn = 0
    total_preds = 0

    # For blocking recall / failures
    blocking_failures = 0
    total_true_links = 0

    for s1_id in all_s1_ids:
        raw_true = ground_truth.get(s1_id, set())
        true_set = set(raw_true) if not isinstance(raw_true, set) else raw_true

        raw_pred = predictions.get(s1_id, set())
        pred_set = set(raw_pred) if not isinstance(raw_pred, set) else raw_pred

        total_true_links += len(true_set)
        total_preds += len(pred_set)

        tp = len(pred_set & true_set)
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)

        global_tp += tp
        global_fp += fp
        global_fn += fn

        # Singleton tracking
        if len(true_set) == 0:
            total_singletons += 1
            if len(pred_set) == 0:
                correct_singletons += 1
            else:
                false_merge_singletons += 1

        # Blocking evaluation if candidate_pairs is provided
        if candidate_pairs is not None:
            cands = set(candidate_pairs.get(s1_id, set()))
            missed_by_blocking = len(true_set - cands)
            blocking_failures += missed_by_blocking

        # Entity-level metrics
        prec, rec, f05 = compute_entity_metrics(pred_set, true_set)
        sum_f05 += f05
        sum_prec += prec
        sum_rec += rec

    macro_f05 = sum_f05 / n_entities
    macro_prec = sum_prec / n_entities
    macro_rec = sum_rec / n_entities

    singleton_acc = (correct_singletons / total_singletons) if total_singletons > 0 else 1.0

    global_prec = (global_tp / (global_tp + global_fp)) if (global_tp + global_fp) > 0 else 0.0
    global_rec = (global_tp / (global_tp + global_fn)) if (global_tp + global_fn) > 0 else 0.0
    denom = 0.25 * global_prec + global_rec
    global_f05 = (1.25 * global_prec * global_rec) / denom if denom > 0 else 0.0

    res = {
        "macro_f05": round(macro_f05, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "singleton_accuracy": round(singleton_acc, 4),
        "total_entities": n_entities,
        "total_singletons": total_singletons,
        "correct_singletons": correct_singletons,
        "false_merge_singletons": false_merge_singletons,
        "true_positives": global_tp,
        "false_positives": global_fp,
        "false_negatives": global_fn,
        "total_predictions": total_preds,
        "total_ground_truth_links": total_true_links,
        "global_precision": round(global_prec, 4),
        "global_recall": round(global_rec, 4),
        "global_f05": round(global_f05, 4),
    }

    if candidate_pairs is not None and total_true_links > 0:
        res["blocking_failures"] = blocking_failures
        res["blocking_recall"] = round((total_true_links - blocking_failures) / total_true_links, 4)

    return res
