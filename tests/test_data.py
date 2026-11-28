import pytest

from football_predictor.data import SENTIMENT_COLUMNS, load_match_data


@pytest.mark.parametrize("sentiment", ["none", "vader", "llm"])
def test_only_the_chosen_sentiment_columns_are_used(sentiment):
    data = load_match_data(sentiment)
    for variant, columns in SENTIMENT_COLUMNS.items():
        for column in columns:
            assert (column in data.X_train.columns) == (variant == sentiment)


def test_no_post_match_information_in_features():
    data = load_match_data("none")
    for leak in ["home_score", "away_score", "full_time_result"]:
        assert leak not in data.X_train.columns


def test_split_is_chronological_and_80_20():
    data = load_match_data("none")
    n_train, n_test = len(data.X_train), len(data.X_test)
    assert n_train == int((n_train + n_test) * 0.8)
    assert data.X_train.index.max() < data.X_test.index.min()


def test_team_names_can_be_excluded():
    data = load_match_data("none", use_team_names=False)
    assert data.team_columns == []
    assert "home_team" not in data.X_train.columns
