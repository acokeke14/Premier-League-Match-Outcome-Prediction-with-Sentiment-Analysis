"""Feature importance and selection for a tuned model.

1. Add random-noise control features, so we know how much "importance" pure
   noise gets.
2. Cluster strongly correlated features (|Spearman r| > 0.7). Permuting one
   feature of a correlated pair understates its importance because the model
   can lean on its twin, so correlated features are permuted together.
3. Grouped permutation importance on the test set, with a one-sided t-test per
   group, Benjamini-Hochberg FDR correction, and a practical-importance floor
   set from the noise features.
4. Grouped recursive feature elimination with time-series CV, reporting both
   the best group count and the 1-standard-error choice.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.model_selection import TimeSeriesSplit

from .metrics import CLASS_CODES, rps

N_NOISE_FEATURES = 10
NOISE_SEED = 0
CORRELATION_THRESHOLD = 0.7
N_REPEATS = 50
PERMUTATION_SEED = 42
ALPHA = 0.05
NOISE_FLOOR_MARGIN_SD = 1
RFECV_SPLITS = 5
NOISE_PREFIX = "random_noise_feature_"
SENTIMENT_LABELS = {"none": "no sentiment", "vader": "VADER sentiment", "llm": "LLM sentiment"}


def add_noise_features(data, n=N_NOISE_FEATURES, seed=NOISE_SEED):
    """Append standard-normal noise columns to the train and test sets."""
    rng = np.random.default_rng(seed)
    names = [f"{NOISE_PREFIX}{i}" for i in range(1, n + 1)]
    train_noise = rng.normal(size=(len(data.X_train), n))
    test_noise = rng.normal(size=(len(data.X_test), n))
    for i, name in enumerate(names):
        data.X_train[name] = train_noise[:, i]
        data.X_test[name] = test_noise[:, i]
    data.numeric_columns = data.numeric_columns + names
    return data


def correlation_groups(X, columns, title, out_dir, threshold=CORRELATION_THRESHOLD):
    """Cluster features by |Spearman r| and save a dendrogram and heatmap.

    Returns a list of groups (lists of column names); uncorrelated features are
    groups of one.
    """
    corr = stats.spearmanr(X[columns]).correlation
    corr = (corr + corr.T) / 2            # remove floating-point asymmetry
    np.fill_diagonal(corr, 1.0)
    distance_threshold = 1 - threshold
    linkage = hierarchy.ward(squareform(1 - np.abs(corr), checks=False))

    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram = hierarchy.dendrogram(linkage, labels=columns, ax=ax, leaf_rotation=90,
                                      color_threshold=distance_threshold)
    ax.axhline(distance_threshold, color="grey", linestyle="--", linewidth=1)
    ax.set_title(f"Feature clustering by Spearman correlation - {title}")
    ax.set_ylabel("Distance (1 - |Spearman r|)")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_dendrogram.png", dpi=200)
    plt.close(fig)

    order = dendrogram["leaves"]
    labels = [columns[i] for i in order]
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr[np.ix_(order, order)], cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    fig.colorbar(image, ax=ax, label="Spearman correlation")
    ax.set_title(f"Feature correlation matrix - {title}")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=200)
    plt.close(fig)

    clusters = {}
    for column, cluster_id in zip(columns, hierarchy.fcluster(linkage, t=distance_threshold,
                                                              criterion="distance")):
        clusters.setdefault(cluster_id, []).append(column)
    correlated = [g for g in clusters.values() if len(g) > 1]
    single = [g for g in clusters.values() if len(g) == 1]
    pd.DataFrame({"correlated_group": [", ".join(g) for g in correlated],
                  "group_size": [len(g) for g in correlated]}
                 ).to_csv(out_dir / "correlated_groups.csv", index=False)
    print(f"{len(correlated)} correlated groups, {len(single)} standalone features")
    return correlated + single


def _predicted_class(proba):
    return np.asarray(CLASS_CODES)[np.argmax(proba, axis=1)]


def grouped_permutation_importance(pipeline, X, y, groups, n_repeats=N_REPEATS,
                                   seed=PERMUTATION_SEED):
    """Increase in RPS (and drop in accuracy) when each group is shuffled together."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    baseline_proba = pipeline.predict_proba(X)
    baseline_rps = rps(y, baseline_proba)
    baseline_accuracy = np.mean(_predicted_class(baseline_proba) == y)

    rows = []
    for group in groups:
        shuffled_rps, shuffled_accuracy = [], []
        for _ in range(n_repeats):
            X_shuffled = X.copy()
            X_shuffled.loc[:, group] = X.loc[:, group].values[rng.permutation(len(X))]
            proba = pipeline.predict_proba(X_shuffled)
            shuffled_rps.append(rps(y, proba))
            shuffled_accuracy.append(np.mean(_predicted_class(proba) == y))
        shuffled_rps, shuffled_accuracy = np.array(shuffled_rps), np.array(shuffled_accuracy)
        rows.append({
            "feature_group": ", ".join(group),
            "n_features_in_group": len(group),
            "baseline_rps": baseline_rps,
            "mean_shuffled_rps": shuffled_rps.mean(),
            "rps_importance_mean": shuffled_rps.mean() - baseline_rps,
            "rps_importance_std": shuffled_rps.std(ddof=1),
            "baseline_accuracy": baseline_accuracy,
            "mean_shuffled_accuracy": shuffled_accuracy.mean(),
            "accuracy_importance_mean": baseline_accuracy - shuffled_accuracy.mean(),
            "accuracy_importance_std": shuffled_accuracy.std(ddof=1),
        })
    return (pd.DataFrame(rows).sort_values("rps_importance_mean", ascending=False)
            .reset_index(drop=True))


def add_significance(results, n_repeats=N_REPEATS, alpha=ALPHA):
    """One-sided t-test (H1: shuffling makes RPS worse), then FDR correction,
    then a practical-importance floor of mean + 1 SD of the noise features."""
    standard_error = results["rps_importance_std"] / np.sqrt(n_repeats)
    zero_variance = standard_error == 0
    t_statistic = results["rps_importance_mean"] / standard_error.where(~zero_variance, 1.0)
    p_value = stats.t.sf(t_statistic, df=n_repeats - 1)
    # With no variance the result is certain either way.
    results["p_value"] = np.where(zero_variance,
                                  (results["rps_importance_mean"] <= 0).astype(float), p_value)
    results["significant_at_05_uncorrected"] = results["p_value"] < alpha
    results["p_value_fdr_adjusted"] = stats.false_discovery_control(results["p_value"],
                                                                    method="bh")
    results["significant_at_05_fdr"] = results["p_value_fdr_adjusted"] <= alpha
    results["importance_pct_of_baseline"] = (results["rps_importance_mean"]
                                             / results["baseline_rps"] * 100)

    noise = results[results["feature_group"].str.startswith(NOISE_PREFIX)]
    if len(noise) != N_NOISE_FEATURES:
        raise ValueError(f"Expected {N_NOISE_FEATURES} noise features as their own groups, "
                         f"found {len(noise)}.")
    floor = (noise["importance_pct_of_baseline"].mean()
             + NOISE_FLOOR_MARGIN_SD * noise["importance_pct_of_baseline"].std(ddof=1))
    print(f"Practical importance floor (from noise features): {floor:.4f}% of baseline RPS")
    results["practically_important"] = (results["significant_at_05_fdr"]
                                        & (results["importance_pct_of_baseline"] > floor))
    return results


def _groups_label(n):
    n = int(n)
    return f"{n} group" if n == 1 else f"{n} groups"


def _split_groups(groups, data):
    numeric = [c for g in groups for c in g if c not in data.team_columns]
    teams = [c for g in groups for c in g if c in data.team_columns]
    return numeric, teams


def grouped_rfecv(spec, data, groups, params, title, out_dir, seed=42):
    """Repeatedly drop the least important group, recording CV RPS at each step."""
    fit_params = spec.fit_params

    def build(current):
        numeric, teams = _split_groups(current, data)
        return spec.pipeline(numeric, teams, seed=seed, params=params, scaler=spec.scaler)

    def cv_rps(current):
        fold_scores = []
        for train_idx, val_idx in TimeSeriesSplit(n_splits=RFECV_SPLITS).split(data.X_train):
            y_fold = data.y_train.iloc[train_idx]
            pipeline = build(current)
            pipeline.fit(data.X_train.iloc[train_idx], y_fold, **fit_params(y_fold))
            fold_scores.append(rps(data.y_train.iloc[val_idx],
                                   pipeline.predict_proba(data.X_train.iloc[val_idx])))
        return np.array(fold_scores)

    current = [g for g in groups if not (len(g) == 1 and g[0].startswith(NOISE_PREFIX))]
    print(f"\nGrouped RFECV starting from {len(current)} groups (noise features excluded)")
    steps = []
    while current:
        scores = cv_rps(current)
        std = scores.std(ddof=1)
        steps.append({
            "step": len(steps) + 1,
            "n_groups": len(current),
            "cv_rps_mean": scores.mean(),
            "cv_rps_std": std,
            "cv_rps_se": std / np.sqrt(RFECV_SPLITS),
            "groups_present": [", ".join(g) for g in current],
        })
        print(f"  {len(current):3d} groups: CV RPS {scores.mean():.4f}")
        if len(current) == 1:
            break

        pipeline = build(current)
        pipeline.fit(data.X_train, data.y_train, **fit_params(data.y_train))
        names = pipeline.named_steps["preprocessing"].get_feature_names_out()
        importance = dict(zip(names, spec.importance(pipeline.named_steps["model"])))
        group_importance = [
            sum(importance.get(f"{'team_names' if c in data.team_columns else 'numeric_stats'}__{c}",
                               0.0) for c in g)
            for g in current
        ]
        dropped = current.pop(int(np.argmin(group_importance)))
        print(f"     dropped: {', '.join(dropped)} "
              f"({spec.importance_label} = {min(group_importance):.5f})")

    results = pd.DataFrame(steps)
    results.to_csv(out_dir / "rfecv_results.csv", index=False)

    best = results.loc[results["cv_rps_mean"].idxmin()]
    # 1-SE rule: the fewest groups whose CV RPS is within one SE of the best.
    within_one_se = results[results["cv_rps_mean"] <= best["cv_rps_mean"] + best["cv_rps_se"]]
    one_se = within_one_se.loc[within_one_se["n_groups"].idxmin()]
    print(f"Best: {_groups_label(best['n_groups'])} (CV RPS {best['cv_rps_mean']:.4f}); "
          f"1-SE rule: {_groups_label(one_se['n_groups'])} (CV RPS {one_se['cv_rps_mean']:.4f})")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(results["n_groups"], results["cv_rps_mean"], yerr=results["cv_rps_se"],
                marker="o", markersize=3, linewidth=1)
    ax.axvline(best["n_groups"], color="green", linestyle="--",
               label=f"Best ({_groups_label(best['n_groups'])})")
    ax.axvline(one_se["n_groups"], color="orange", linestyle="--",
               label=f"1-SE rule ({_groups_label(one_se['n_groups'])})")
    ax.set_xlabel("Number of feature groups remaining")
    ax.set_ylabel("CV RPS (TimeSeriesSplit, lower is better)")
    ax.set_title(f"Grouped RFECV - {title}")
    ax.invert_xaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rfecv_curve.png", dpi=200)
    plt.close(fig)
    return results


def run_feature_analysis(spec, data, sentiment, out_dir):
    """Full analysis for one model and sentiment variant; writes CSVs and plots to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    title = f"{spec.display_name} ({SENTIMENT_LABELS[sentiment]})"
    params = spec.tuned_params[sentiment]

    data = add_noise_features(data)
    groups = correlation_groups(data.X_train, data.numeric_columns, title, out_dir)
    groups += [[team] for team in data.team_columns]

    pipeline = spec.pipeline(data.numeric_columns, data.team_columns, params=params,
                             scaler=spec.scaler)
    pipeline.fit(data.X_train, data.y_train, **spec.fit_params(data.y_train))
    print(f"Tuned model: train RPS {rps(data.y_train, pipeline.predict_proba(data.X_train)):.4f}, "
          f"test RPS {rps(data.y_test, pipeline.predict_proba(data.X_test)):.4f}")

    importance = grouped_permutation_importance(pipeline, data.X_test, data.y_test, groups)
    importance = add_significance(importance)
    importance.to_csv(out_dir / "permutation_importance.csv", index=False)

    grouped_rfecv(spec, data, groups, spec.rfecv_params.get(sentiment, params), title, out_dir)
