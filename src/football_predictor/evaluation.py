"""Test-set evaluation of the final models.

1. Each model against three baselines: always predict a home win, the training
   set's outcome frequencies, and Bet365's implied probabilities (normalised to
   remove the bookmaker's margin). Paired Wilcoxon signed-rank tests on
   per-match RPS, Benjamini-Hochberg corrected within each model's three tests.
2. The models against each other (raw p-values: these sit outside any one
   model's family of baseline tests).
3. Each model's three sentiment variants: a Friedman test, followed by pairwise
   Wilcoxon tests with BH correction only if the Friedman test is significant.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score

from .data import REPO_ROOT, SENTIMENT_VARIANTS, load_match_data
from .metrics import CLASS_CODES, rps_per_match
from .models import MODELS

ODDS_PATH = REPO_ROOT / "data" / "betting_odds_final_file.csv"
ODDS_COLUMNS = ["norm_prob_away", "norm_prob_draw", "norm_prob_home"]   # A, D, H order
ALPHA = 0.05

# Short names used in the dissertation's tables.
SHORT_NAMES = {"logistic_regression": "LR", "random_forest": "RF", "xgboost": "XGB"}
# The evaluation used the unrounded XGBoost learning rate for all three
# variants, fitted single-threaded (see models.py on thread count).
EVALUATION_OVERRIDES = {"xgboost": {"learning_rate": 0.017352, "n_jobs": 1}}


def final_model_probabilities(model, sentiment):
    """Fit the tuned model on the training set; return (test probabilities, data)."""
    spec = MODELS[model]
    data = load_match_data(sentiment, use_team_names=spec.uses_team_names)
    params = {**spec.tuned_params[sentiment], **EVALUATION_OVERRIDES.get(model, {})}
    pipeline = spec.pipeline(data.numeric_columns, data.team_columns, params=params,
                             scaler=spec.scaler)
    pipeline.fit(data.X_train, data.y_train, **spec.fit_params(data.y_train))
    return pipeline.predict_proba(data.X_test), data


def baseline_probabilities(data):
    """Test-set probabilities for the three baselines."""
    n_test = len(data.y_test)
    frequencies = np.bincount(data.y_train, minlength=len(CLASS_CODES)) / len(data.y_train)

    odds = pd.read_csv(ODDS_PATH, encoding="utf-8-sig", na_values=["N/A"])
    odds["date"] = pd.to_datetime(odds["date"], format="%Y-%m-%d")
    aligned = data.test_fixtures.merge(odds, on=["date", "home_team", "away_team"], how="left")
    missing = aligned[ODDS_COLUMNS].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{missing.sum()} test fixture(s) have no matching odds row - "
                         "check dates and team names in the odds file.")

    return {
        "Home-Only": np.tile([0.0, 0.0, 1.0], (n_test, 1)),
        "Frequency": np.tile(frequencies, (n_test, 1)),
        "Betting Odds": aligned[ODDS_COLUMNS].to_numpy(),
    }


def _bh(p_values):
    adjusted = stats.false_discovery_control(p_values, method="bh")
    return adjusted, adjusted <= ALPHA


def _summary_row(name, y_true, proba):
    predicted = np.asarray(CLASS_CODES)[np.argmax(proba, axis=1)]
    return {"model": name, "test_rps": rps_per_match(y_true, proba).mean(),
            "accuracy": accuracy_score(y_true, predicted)}


def compare_with_baselines(out_dir):
    """Steps 1 and 2: models (no sentiment) vs baselines and vs each other."""
    per_match, summary = {}, []
    data = None
    for model, short in SHORT_NAMES.items():
        proba, data = final_model_probabilities(model, "none")
        per_match[short] = rps_per_match(data.y_test, proba)
        summary.append(_summary_row(short, data.y_test, proba))

    baselines = baseline_probabilities(data)
    for name, proba in baselines.items():
        per_match[name] = rps_per_match(data.y_test, proba)
        summary.append(_summary_row(name, data.y_test, proba))

    train_share = np.bincount(data.y_train, minlength=3) / len(data.y_train)
    print("Training-set outcome shares (A, D, H): " + ", ".join(f"{s:.1%}" for s in train_share))

    rows = []
    for short in SHORT_NAMES.values():
        tests = [stats.wilcoxon(per_match[short], per_match[b]) for b in baselines]
        adjusted, significant = _bh([t.pvalue for t in tests])
        for baseline, test, p_adj, sig in zip(baselines, tests, adjusted, significant):
            rows.append({"model": short, "comparison": f"{short} vs {baseline}",
                         "wilcoxon_statistic": test.statistic, "raw_p_value": test.pvalue,
                         "p_value_fdr_adjusted": p_adj, "significant_at_05_fdr": sig})
    baseline_results = (pd.DataFrame(rows).sort_values(["model", "raw_p_value"])
                        .reset_index(drop=True))

    pairs = [("RF", "XGB"), ("RF", "LR"), ("LR", "XGB")]
    model_results = pd.DataFrame([
        {"comparison": f"{a} vs {b}", **dict(zip(("wilcoxon_statistic", "raw_p_value"),
                                                 stats.wilcoxon(per_match[a], per_match[b])))}
        for a, b in pairs
    ])

    pd.DataFrame(summary).to_csv(out_dir / "test_set_summary.csv", index=False)
    baseline_results.to_csv(out_dir / "baseline_comparisons.csv", index=False)
    model_results.to_csv(out_dir / "model_vs_model.csv", index=False)
    print("\n" + pd.DataFrame(summary).to_string(index=False, float_format="%.4f"))
    print("\n" + baseline_results.to_string(index=False))
    print("\n" + model_results.to_string(index=False))


def compare_sentiment_variants(out_dir):
    """Step 3: does adding VADER or LLM sentiment change each model's test RPS?"""
    rows = []
    for model, short in SHORT_NAMES.items():
        per_match = {}
        for sentiment in SENTIMENT_VARIANTS:
            proba, data = final_model_probabilities(model, sentiment)
            per_match[sentiment] = rps_per_match(data.y_test, proba)
            print(f"{short} [{sentiment}] test RPS: {per_match[sentiment].mean():.4f}")

        friedman = stats.friedmanchisquare(*per_match.values())
        rows.append({"model": short, "test": "Friedman (none vs vader vs llm)",
                     "statistic": friedman.statistic, "raw_p_value": friedman.pvalue})
        if friedman.pvalue >= ALPHA:
            print(f"{short}: Friedman p = {friedman.pvalue:.4f}, so no pairwise tests.")
            continue

        pairs = [("none", "vader"), ("none", "llm"), ("vader", "llm")]
        tests = [stats.wilcoxon(per_match[a], per_match[b]) for a, b in pairs]
        adjusted, significant = _bh([t.pvalue for t in tests])
        for (a, b), test, p_adj, sig in zip(pairs, tests, adjusted, significant):
            rows.append({"model": short, "test": f"Wilcoxon {a} vs {b}",
                         "statistic": test.statistic, "raw_p_value": test.pvalue,
                         "p_value_fdr_adjusted": p_adj, "significant_at_05_fdr": sig})

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "sentiment_comparison.csv", index=False)
    print("\n" + results.to_string(index=False))


def run_evaluation(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    compare_with_baselines(out_dir)
    compare_sentiment_variants(out_dir)
