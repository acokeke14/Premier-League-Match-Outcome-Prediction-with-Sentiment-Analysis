"""Hyperparameter search with a seed-robustness check.

Each run does a 100-candidate RandomizedSearchCV (TimeSeriesSplit, scored on
RPS) three times, varying either the model's random seed or the search's
random seed while the other stays fixed. The top 5 candidates of each run are
refitted on the full training set and also scored on the test set, so we can
see which configurations keep reappearing. The final configuration is chosen
on cross-validated RPS only; the test scores are recorded for reference.
"""
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from .metrics import CLASS_LABELS, rps, rps_scorer

SEEDS = (42, 7, 123)
FIXED_SEED = 42
N_CANDIDATES = 100
N_SPLITS = 5
TOP_K = 5


def _search_space(spec):
    space = dict(spec.search_space)
    if spec.search_scalers:
        space["preprocessing__numeric_stats"] = spec.search_scalers
    return space


def _evaluate(pipeline, data):
    """Train/test RPS plus per-class precision, recall and F1 on the test set."""
    test_proba = pipeline.predict_proba(data.X_test)
    report = classification_report(data.y_test, pipeline.predict(data.X_test),
                                   target_names=CLASS_LABELS, output_dict=True)
    row = {
        "train_rps": rps(data.y_train, pipeline.predict_proba(data.X_train)),
        "test_rps": rps(data.y_test, test_proba),
        "accuracy": report["accuracy"],
    }
    for label in CLASS_LABELS:
        row[f"{label}_precision"] = report[label]["precision"]
        row[f"{label}_recall"] = report[label]["recall"]
        row[f"{label}_f1"] = report[label]["f1-score"]
    return row


def run_seed_check(spec, data, vary="model_seed", seeds=SEEDS, n_candidates=N_CANDIDATES):
    """Run one search per seed and return the top candidates of each as a table.

    vary: "model_seed" (model random_state changes, search seed fixed) or
          "search_seed" (which candidates get sampled changes, model seed fixed).
    """
    if vary not in ("model_seed", "search_seed"):
        raise ValueError("vary must be 'model_seed' or 'search_seed'")

    fit_params = spec.fit_params(data.y_train)
    rows = []
    for seed in seeds:
        model_seed = seed if vary == "model_seed" else FIXED_SEED
        search_seed = seed if vary == "search_seed" else FIXED_SEED
        print(f"\n=== {spec.display_name}: {vary} = {seed} ===")

        pipeline = spec.pipeline(data.numeric_columns, data.team_columns, seed=model_seed,
                                 scaler=spec.search_scalers[0] if spec.search_scalers else None)
        search = RandomizedSearchCV(
            pipeline, _search_space(spec), n_iter=n_candidates,
            cv=TimeSeriesSplit(n_splits=N_SPLITS), scoring=rps_scorer,
            random_state=search_seed, n_jobs=-1, verbose=1,
        )
        search.fit(data.X_train, data.y_train, **fit_params)

        scores = search.cv_results_["mean_test_score"]   # negative RPS
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K]
        for rank, idx in enumerate(top, start=1):
            params = search.cv_results_["params"][idx]
            candidate = clone(pipeline).set_params(**params)
            candidate.fit(data.X_train, data.y_train, **fit_params)
            row = {vary: seed, "rank": rank, "cv_rps": -scores[idx], **_evaluate(candidate, data)}
            row.update({name: str(value) if hasattr(value, "fit") else value
                        for name, value in params.items()})
            rows.append(row)
            print(f"  rank {rank}: CV RPS {row['cv_rps']:.4f}, test RPS {row['test_rps']:.4f}")
    return pd.DataFrame(rows)
