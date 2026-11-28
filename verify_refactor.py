"""Temporary check (step 5): do the refactored outputs match the dissertation's?

Compares each new CSV in results/<model>/<variant>/ with the original file
saved next to it. Delete this script and the original files once everything
matches.

    python verify_refactor.py
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
PREFIX = {"logistic_regression": "logreg", "random_forest": "rf", "xgboost": "xgb"}
# Parallel tree models can differ in the last few decimal places between runs.
TINY = 1e-4
VARIANT_TAG = {"no_sentiment": "", "llm_sentiment": "_LLM", "vader_sentiment": "_VADER"}


def original_names(model, variant):
    p, v = PREFIX[model], VARIANT_TAG[variant]
    return {
        "permutation_importance.csv": f"{p}{v}_classifier_permutation_importance.csv",
        "rfecv_results.csv": f"{p}{v}_classifier_rfecv_results.csv",
        "correlated_groups.csv": f"{p}{v}_correlated_groups.csv",
        "search_top5_model_seed.csv": f"top5_{p}{v}_classifier_results_model_seed_check.csv",
        "search_top5_search_seed.csv": f"top5_{p}{v}_classifier_results_search_seed_check.csv",
    }


def _groups(path, column):
    old = pd.read_csv(path)
    values = old[column]
    return sorted(", ".join(ast.literal_eval(v)) if str(v).startswith("[") else v for v in values)


def compare(new_path, old_path):
    new, old = pd.read_csv(new_path), pd.read_csv(old_path)
    name = new_path.name

    if name == "correlated_groups.csv":
        same = sorted(new["correlated_group"]) == _groups(old_path, "Correlated Group")
        return same, "groups identical" if same else "groups differ"

    if name == "permutation_importance.csv":
        new, old = new.set_index("feature_group"), old.set_index("feature_group")
        if set(new.index) != set(old.index):
            return False, "different feature groups"
        old = old.loc[new.index]
    if name.startswith("search_top5"):
        old = old.rename(columns={"model_random_state": "model_seed",
                                  "search_random_state": "search_seed",
                                  "preprocessing": "preprocessing__numeric_stats"})
        old = old[[c for c in new.columns if c in old.columns]]
    if name == "rfecv_results.csv" and len(new) != len(old):
        return False, f"{len(new)} vs {len(old)} elimination steps"

    worst, mismatched = 0.0, []
    for column in new.columns:
        if column not in old.columns:
            continue
        a, b = new[column].to_numpy(), old[column].to_numpy()
        if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
            diff = np.nanmax(np.abs(a.astype(float) - b.astype(float))) if len(a) else 0.0
            worst = max(worst, diff)
            if not np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True):
                mismatched.append(f"{column} (max diff {diff:.2e})")
        elif [str(x) for x in a] != [str(x) for x in b]:
            mismatched.append(column)
    if mismatched:
        if worst < TINY and not any("max diff" not in m for m in mismatched):
            return True, f"near-identical (largest difference {worst:.1e}, floating-point level)"
        return False, "differs in: " + ", ".join(mismatched)
    return True, f"match (largest numeric difference {worst:.1e})"


def main():
    all_ok = True
    for model in PREFIX:
        for variant in VARIANT_TAG:
            folder = RESULTS / model / variant
            for new_name, old_name in original_names(model, variant).items():
                new_path, old_path = folder / new_name, folder / old_name
                if not new_path.exists() or not old_path.exists():
                    continue
                ok, message = compare(new_path, old_path)
                all_ok &= ok
                print(f"{'OK  ' if ok else 'DIFF'} {model}/{variant}/{new_name}: {message}")
    print("\nAll compared files match." if all_ok else "\nSome files differ - see above.")


if __name__ == "__main__":
    main()
