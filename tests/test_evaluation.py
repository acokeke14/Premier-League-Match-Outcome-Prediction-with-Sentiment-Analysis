import numpy as np

from football_predictor.data import load_match_data
from football_predictor.evaluation import baseline_probabilities


def test_baselines_are_valid_probabilities_for_every_test_match():
    data = load_match_data("none")
    for name, proba in baseline_probabilities(data).items():
        assert proba.shape == (len(data.y_test), 3), name
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6), name
