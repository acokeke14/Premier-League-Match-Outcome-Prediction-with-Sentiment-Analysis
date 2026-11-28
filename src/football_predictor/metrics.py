"""Ranked Probability Score (RPS), the main evaluation metric.

RPS treats the outcome as ordered (away win < draw < home win), so a forecast
that puts weight on a draw is penalised less for a home win than one that
backed an away win. Lower is better; 0 is a perfect forecast.
"""
import numpy as np
from sklearn.metrics import make_scorer

# Ordinal order of the three outcomes. Labels are stored as 0/1/2 in this
# order, which also matches the order of predict_proba columns.
CLASS_LABELS = ("A", "D", "H")
CLASS_CODES = (0, 1, 2)


def rps_per_match(y_true, y_proba, classes=CLASS_CODES):
    """RPS of each match.

    y_true: true labels, each one of `classes`.
    y_proba: (n_matches, n_classes) probabilities, columns in `classes` order.
    """
    y_proba = np.asarray(y_proba, dtype=float)
    onehot = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    cumulative_gap = np.cumsum(y_proba, axis=1) - np.cumsum(onehot, axis=1)
    return (cumulative_gap ** 2).sum(axis=1) / (len(classes) - 1)


def rps(y_true, y_proba, classes=CLASS_CODES):
    """Mean RPS over all matches."""
    return float(rps_per_match(y_true, y_proba, classes).mean())


# For RandomizedSearchCV: uses predict_proba, and lower RPS is better.
rps_scorer = make_scorer(rps, greater_is_better=False, response_method="predict_proba")
