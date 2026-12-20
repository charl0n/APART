"""Detection metrics at a threshold (those of Table IV, and in full for the end-to-end run),
and the threshold with the highest F1 on the test set."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The threshold with the highest F1 on these labels; ties go to the higher threshold.

    The candidates are the scores themselves (a subgraph is reported if its score is at
    least the threshold).
    """
    order = np.argsort(-scores, kind="stable")
    ranked, malicious = scores[order], labels[order] == 1
    tp = np.cumsum(malicious)
    fp = np.cumsum(~malicious)
    # Only the last position of a run of equal scores is a possible cut.
    cuts = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))
    f1 = 2 * tp[cuts] / (2 * tp[cuts] + fp[cuts] + (malicious.sum() - tp[cuts]))
    return float(ranked[cuts[int(np.argmax(f1))]])


def evaluate(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    """Precision, recall, accuracy and F1 when the subgraphs scoring at least ``threshold``
    are reported."""
    predicted, malicious = scores >= threshold, labels == 1
    tp, fp = int((predicted & malicious).sum()), int((predicted & ~malicious).sum())
    fn = int((~predicted & malicious).sum())
    ratio = lambda part, whole: part / whole if whole else 0.0
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "accuracy": ratio(int((predicted == malicious).sum()), len(labels)),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def detailed(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    """The metrics of ``evaluate`` and further ones, kept by the end-to-end run."""
    predicted, malicious = scores >= threshold, labels == 1
    tp, fp = int((predicted & malicious).sum()), int((predicted & ~malicious).sum())
    fn, tn = int((~predicted & malicious).sum()), int((~predicted & ~malicious).sum())
    ratio = lambda part, whole: part / whole if whole else 0.0
    return {
        **evaluate(scores, labels, threshold),
        "fpr": ratio(fp, fp + tn),
        "fnr": ratio(fn, fn + tp),
        "mcc": ratio(tp * tn - fp * fn, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "threshold": threshold,
    }
