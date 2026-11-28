import numpy as np
import pytest

from football_predictor.metrics import rps


def test_perfect_forecast_scores_zero():
    assert rps([0, 1, 2], np.eye(3)) == 0.0


def test_confident_opposite_outcome_scores_one():
    # Certain away win, but the home side won: the worst possible forecast.
    assert rps([2], [[1.0, 0.0, 0.0]]) == pytest.approx(1.0)


def test_ordering_is_respected():
    # Backing a draw is closer to a home win than backing an away win is.
    assert rps([2], [[0.0, 1.0, 0.0]]) < rps([2], [[1.0, 0.0, 0.0]])


def test_matches_worked_example():
    # Forecast (0.2, 0.3, 0.5), home win. Cumulative gaps: 0.2, 0.5, 0.
    expected = (0.2 ** 2 + 0.5 ** 2) / 2
    assert rps([2], [[0.2, 0.3, 0.5]]) == pytest.approx(expected)


def test_mean_over_matches():
    proba = [[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]]
    assert rps([2, 0], proba) == pytest.approx(((0.2 ** 2 + 0.5 ** 2) / 2 + 0.0) / 2)
