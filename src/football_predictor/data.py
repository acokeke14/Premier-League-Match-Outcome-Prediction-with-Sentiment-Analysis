"""Loading the match dataset and making the chronological train/test split."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .metrics import CLASS_LABELS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data" / "model_input_full_features_with_pi_ratings.csv"

TARGET = "full_time_result"
TEAM_COLUMNS = ["home_team", "away_team"]

# Identifiers, the target, and anything only known after kick-off.
NON_FEATURE_COLUMNS = [
    "home_score", "away_score", TARGET, "season", "match_id", "date", "is_matchweek1",
]

SENTIMENT_COLUMNS = {
    "vader": ["home_sentiment_vader", "away_sentiment_vader"],
    "llm": ["home_sentiment_llm", "away_sentiment_llm"],
}
SENTIMENT_VARIANTS = ("none", "vader", "llm")

TEST_FRACTION = 0.2


@dataclass
class MatchData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series      # outcome codes: 0 = away win, 1 = draw, 2 = home win
    y_test: pd.Series
    numeric_columns: list
    team_columns: list
    test_fixtures: pd.DataFrame = None   # date, home_team, away_team of each test match


def load_match_data(sentiment="none", use_team_names=True, path=DEFAULT_DATASET):
    """Load the feature set and split it chronologically.

    sentiment: which news-sentiment features to include ("none", "vader" or "llm").
    use_team_names: include home/away team as (ordinal-encoded) features.
    The last TEST_FRACTION of matches by date is held out, so the model is
    never trained on matches played after the ones it is tested on.
    """
    if sentiment not in SENTIMENT_VARIANTS:
        raise ValueError(f"sentiment must be one of {SENTIMENT_VARIANTS}, got {sentiment!r}")

    matches = pd.read_csv(path, encoding="utf-8-sig", na_values=["N/A"])
    matches["date"] = pd.to_datetime(matches["date"], format="%Y-%m-%d")
    matches = matches.sort_values("date").reset_index(drop=True)

    excluded = list(NON_FEATURE_COLUMNS)
    for variant, columns in SENTIMENT_COLUMNS.items():
        if variant != sentiment:
            excluded += columns
    if not use_team_names:
        excluded += TEAM_COLUMNS

    feature_columns = [c for c in matches.columns if c not in excluded]
    team_columns = [c for c in feature_columns if c in TEAM_COLUMNS]
    numeric_columns = [c for c in feature_columns if c not in TEAM_COLUMNS]

    # Each team's first match has no rolling-average history yet.
    n_before = len(matches)
    matches = matches.dropna(subset=numeric_columns).reset_index(drop=True)
    print(f"Dropped {n_before - len(matches)} matches without prior-form history; "
          f"{len(matches)} remain.")

    X = matches[feature_columns]
    y = matches[TARGET].map({label: code for code, label in enumerate(CLASS_LABELS)})

    split = int(len(matches) * (1 - TEST_FRACTION))
    return MatchData(
        X_train=X.iloc[:split].copy(),
        X_test=X.iloc[split:].copy(),
        y_train=y.iloc[:split],
        y_test=y.iloc[split:],
        numeric_columns=numeric_columns,
        team_columns=team_columns,
        test_fixtures=matches.loc[split:, ["date", *TEAM_COLUMNS]].reset_index(drop=True),
    )
