"""Shared feature and decision-threshold contract for the temporal MLP."""

from __future__ import annotations

import numpy as np

FEATURE_COLUMNS = [
    "value",
    "time",
    "amount_log",
    "amount_deviation",
    "sender_transaction_count",
    "receiver_transaction_count",
    "sender_total_amount",
    "receiver_total_amount",
]

TARGET_COLUMN = "isFraud"
THRESHOLD_SELECTION_METHOD = "maximum validation F1; highest threshold on ties"


def select_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose a decision threshold from validation probabilities only."""
    labels = np.asarray(y_true).reshape(-1)
    scores = np.asarray(probabilities, dtype=np.float64).reshape(-1)

    if labels.size == 0 or labels.size != scores.size:
        raise ValueError("Labels and probabilities must have the same non-zero length.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be binary values 0 or 1.")

    positive_count = int(np.sum(labels == 1))
    if positive_count == 0 or positive_count == labels.size:
        raise ValueError("Threshold selection requires both label classes.")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order] == 1
    group_ends = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )

    true_positives = np.cumsum(sorted_labels)[group_ends]
    predicted_positives = group_ends + 1
    false_positives = predicted_positives - true_positives
    false_negatives = positive_count - true_positives
    denominators = 2 * true_positives + false_positives + false_negatives
    f1_scores = np.divide(
        2 * true_positives,
        denominators,
        out=np.zeros_like(true_positives, dtype=np.float64),
        where=denominators != 0,
    )

    best_f1 = np.max(f1_scores)
    best_threshold = np.max(sorted_scores[group_ends][f1_scores == best_f1])
    return float(best_threshold)
