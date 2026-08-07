# load in the relevant packages

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier


from scipy.stats import spearmanr
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from sklearn.metrics import classification_report

#---------------------------------------------------------------------------------------------------------
# data processing: load in csv, make sure it can be read, Sort fixtures so that they are in chronological
# order, break up csv into appropriate columns that can be fed into the pipeline/model.

dataset = "Fotmob_Dataset/model_input_full_features_with_pi_ratings.csv"

# load csv. The date column is assumed to be sorted in chronological order already
match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])

# Ensure date column is datetime data type for appropriate chronological sorting
match_data["date"] = pd.to_datetime(match_data["date"], format="%d/%m/%Y")

# Sort matches by chronological order. Makes sure index is in line with this chronological ordering.
match_data = match_data.sort_values("date").reset_index(drop=True)

classifier_output_column = "full_time_result"      # values: "H", "D", or "A"

#  Decide which columns are features vs which must be excluded
excluded_columns = ["home_score", "away_score", "full_time_result", "season", "match_id", "date"]

feature_columns = []
for feature in match_data.columns:
    if feature not in excluded_columns:
        feature_columns.append(feature)

team_name_columns = ["home_team", "away_team"]

numeric_stat_columns = []
for numeric_col in feature_columns:
    if numeric_col not in team_name_columns:
        numeric_stat_columns.append(numeric_col)

# Remove matches with incomplete rolling-average history.
rows_before_cleaning = len(match_data)
match_data = match_data.dropna(subset=numeric_stat_columns).reset_index(drop=True)
rows_removed = rows_before_cleaning - len(match_data)

print(f"Removed {rows_removed} matches with incomplete rolling-average history "
      f"(each team's first match in the dataset, before any prior-form data "
      f"exists). {len(match_data)} matches remain.")

feature_data = match_data[feature_columns].copy()
match_results = match_data[classifier_output_column].copy()

# split data into training and testing set. 80/20 split
separation_point = int(len(match_data) * 0.8)

training_input = feature_data[:separation_point]
test_input = feature_data[separation_point:]

classifier_training_answers = match_results[:separation_point]
classifier_test_answers = match_results[separation_point:]
#---------------------------------------------------------------------------------------
# noise floor functionality

N_NOISE_FEATURES = 10
noise_rng = np.random.default_rng(0)
training_input = training_input.copy()
test_input = test_input.copy()

noise_feature_names = [f"random_noise_feature_{i}" for i in range(1, N_NOISE_FEATURES + 1)]
train_noise_values = noise_rng.normal(size=(len(training_input), N_NOISE_FEATURES))
test_noise_values = noise_rng.normal(size=(len(test_input), N_NOISE_FEATURES))

for i, noise_col in enumerate(noise_feature_names):
    training_input[noise_col] = train_noise_values[:, i]
    test_input[noise_col] = test_noise_values[:, i]
    numeric_stat_columns.append(noise_col)




#----------------------------------------------------------------------------------------------
# correlation clustering: identify groups of correlated numeric features
# key definitons
correlation_threshold = 0.7
distance_threshold = 1 - correlation_threshold
# carries out spearman correlation on the numeric stat columns from the dataset
correlation_result = spearmanr(training_input[numeric_stat_columns])

# pulls the acutal correlation numbers from the above variable as an n x n numpy array
corr_matrix = correlation_result.correlation

# safety net for rest of code - if two columns are passed in the code breaks as the subsequent code expects
# a matrix from this step
if len(numeric_stat_columns) == 2:
    corr_matrix = np.array([[1.0, corr_matrix], [corr_matrix, 1.0]])

# force exact symmetryin the matrix and makes a perfect diagonal (since every feature should correlate
# perfectly with itself)
corr_matrix = (corr_matrix + corr_matrix.T) / 2
np.fill_diagonal(corr_matrix, 1.0)

# converts correlation into distance metric
distance_matrix = 1 - np.abs(corr_matrix)

# Ward hierarchical clustering on the condensed form of the distance matrix
condensed_distance = squareform(distance_matrix, checks=False)
linkage_matrix = hierarchy.ward(condensed_distance) # record of merge history

# dendrogram
fig, ax = plt.subplots(figsize=(12, 6))
dendro = hierarchy.dendrogram(linkage_matrix, labels=numeric_stat_columns, ax=ax, leaf_rotation=90,
                     color_threshold=distance_threshold)
ax.axhline(y=distance_threshold, color="grey", linestyle="--", linewidth=1)
ax.set_title("Hierarchical clustering of numeric features (Spearman correlation distance)")
ax.set_ylabel("Distance (1 - |Spearman r|)")
fig.tight_layout()
fig.savefig("feature_correlation_dendrogram.png", dpi=200)
plt.close(fig)

leaf_order = dendro["leaves"]
ordered_labels = [numeric_stat_columns[i] for i in leaf_order]
ordered_corr_matrix = corr_matrix[np.ix_(leaf_order, leaf_order)]

# --- heatmap
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(ordered_corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(ordered_labels)))
ax.set_yticks(range(len(ordered_labels)))
ax.set_xticklabels(ordered_labels, rotation=90, fontsize=6)
ax.set_yticklabels(ordered_labels, fontsize=6)
fig.colorbar(im, ax=ax, label="Spearman correlation")
ax.set_title("Correlation matrix - numeric rolling-average features")
fig.tight_layout()
fig.savefig("feature_correlation_heatmap.png", dpi=200)
plt.close(fig)



# cuts the dendogram at a distance 0.3. Any features that merged at that distance or less have the same
# cluster id
cluster_ids = hierarchy.fcluster(linkage_matrix, t=distance_threshold, criterion="distance")

# zips feature names with cluster id
feature_clusters = {}
for feature_name, cluster_id in zip(numeric_stat_columns, cluster_ids):
    feature_clusters.setdefault(cluster_id, []).append(feature_name)

# sorts columns into correlated groups or single standalone columns
correlated_groups = []
standalone_numeric_features = []
for members in feature_clusters.values():
    if len(members) > 1:
        correlated_groups.append(members)
    else:
        standalone_numeric_features.append(members[0])

# prints correlated groups and standalone columns
print(f"\nCorrelation clustering (threshold |r| > {correlation_threshold}):")
for group in correlated_groups:
    print(f"  Correlated group: {group}")
print(f"{len(correlated_groups)} correlated group(s) found, "
      f"{len(standalone_numeric_features)} standalone numeric feature(s).")

# --- assemble the final grouping to use for grouped permutation importance
permutation_groups = (
    correlated_groups
    + [[feature] for feature in standalone_numeric_features]
    + [["home_team"], ["away_team"]]
)

# prints final groups
print("\nFinal permutation-importance groups:")
for group in permutation_groups:
    print(f"  {group}")



#---------------------------------------------------------------------------------------------------------
# preprocessing: passthrough numeric stats, one-hot encode team names

preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", "passthrough", numeric_stat_columns),
    ("team_names", OneHotEncoder(handle_unknown="ignore"), team_name_columns),
])

#---------------------------------------------------------------------------------------------------------
# Best configuration found via multi-seed RandomizedSearchCV robustness check.
# (seed 123, rank 1: CV RPS 0.2162, Test RPS 0.2225)

classifier_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", RandomForestClassifier(
        n_estimators=502,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=5,
        max_features=0.5,
        min_impurity_decrease=0.005,
        bootstrap=True,
        max_samples=0.5,
        criterion='entropy',
        class_weight="balanced",   # accounts for uneven numbers of H/D/A results
        random_state=123,           # makes results reproducible
        n_jobs=-1,                 # use all available CPU cores
    )),
])

#---------------------------------------------------------------------------------------------------------
# RPS calculation as a function

def rps_score(y_true, y_proba, classes_order):

    class_to_onehot = {}
    for idx, cls in enumerate(classes_order):
        vec = [0] * len(classes_order)
        vec[idx] = 1
        class_to_onehot[cls] = vec

    k = len(classes_order)
    rps_list = []
    for true_label, probs in zip(y_true, y_proba):
        actual = class_to_onehot[true_label]
        cum_pred, cum_actual, total = 0, 0, 0
        for n in range(k):
            cum_pred += probs[n]
            cum_actual += actual[n]
            total += (cum_pred - cum_actual) ** 2
        rps_list.append(total / (k - 1))

    return np.mean(rps_list)

#---------------------------------------------------------------------------------------------------------
# fit the final model directly - no search involved

classifier_pipeline.fit(training_input, classifier_training_answers)

# predictions on test set
classifier_predicted_result = classifier_pipeline.predict(test_input)
test_prob_dist = classifier_pipeline.predict_proba(test_input)

# predictions on training set (for overfitting check)
train_prob_dist = classifier_pipeline.predict_proba(training_input)

#---------------------------------------------------------------------------------------------------------
#evaluation

# confirm class order matches what rps_score expects
model_classes = classifier_pipeline.named_steps['model'].classes_
print("Model classes_ order:", model_classes)

train_rps = rps_score(classifier_training_answers.tolist(), train_prob_dist, classes_order=['A', 'D', 'H'])
test_rps = rps_score(classifier_test_answers.tolist(), test_prob_dist, classes_order=['A', 'D', 'H'])

classifier_report = classification_report(classifier_test_answers, classifier_predicted_result)
print("Classifier Report:", classifier_report, sep="\n")

print(f"Train RPS: {train_rps:.4f}")
print(f"Test RPS:  {test_rps:.4f}")


#-------------------------------------------------------------------------------------------------------------

# permutation importance


from sklearn.metrics import accuracy_score

N_REPEATS = 50          # more repeats -> more stable estimate, at linear extra cost
RANDOM_STATE = 42

def grouped_permutation_importance(pipeline, X, y_true, groups, classes_order,
                                    n_repeats=N_REPEATS, random_state=RANDOM_STATE):

    rng = np.random.default_rng(random_state)
    y_true_list = y_true.tolist()
    n_rows = len(X)

    baseline_proba = pipeline.predict_proba(X)
    baseline_rps = rps_score(y_true_list, baseline_proba, classes_order=classes_order)
    baseline_preds = np.array(classes_order)[np.argmax(baseline_proba, axis=1)]
    baseline_accuracy = accuracy_score(y_true_list, baseline_preds)

    results = []
    for group in groups:
        repeat_rps = []
        repeat_accuracy = []
        for _ in range(n_repeats):
            shuffle_idx = rng.permutation(n_rows)
            X_shuffled = X.copy()
            # shuffle every column in the group using the SAME index order, so their
            # mutual correlation structure survives the shuffle - only their relationship
            # to the target and to the rest of the features is broken
            X_shuffled.loc[:, group] = X.loc[:, group].values[shuffle_idx]

            shuffled_proba = pipeline.predict_proba(X_shuffled)
            repeat_rps.append(rps_score(y_true_list, shuffled_proba, classes_order=classes_order))

            shuffled_preds = np.array(classes_order)[np.argmax(shuffled_proba, axis=1)]
            repeat_accuracy.append(accuracy_score(y_true_list, shuffled_preds))

        repeat_rps = np.array(repeat_rps)
        repeat_accuracy = np.array(repeat_accuracy)

        results.append({
            "feature_group": ", ".join(group),
            "n_features_in_group": len(group),
            "baseline_rps": baseline_rps,
            "mean_shuffled_rps": repeat_rps.mean(),
            "rps_importance_mean": repeat_rps.mean() - baseline_rps,   # RPS: higher = worse, so this is positive when the group matters
            "rps_importance_std": repeat_rps.std(ddof=1),
            "baseline_accuracy": baseline_accuracy,
            "mean_shuffled_accuracy": repeat_accuracy.mean(),
            "accuracy_importance_mean": baseline_accuracy - repeat_accuracy.mean(),  # accuracy: higher = better, so this is positive when the group matters
            "accuracy_importance_std": repeat_accuracy.std(ddof=1),
        })

    return pd.DataFrame(results)

permutation_importance_results = grouped_permutation_importance(
    pipeline=classifier_pipeline,
    X=test_input,
    y_true=classifier_test_answers,
    groups=permutation_groups,
    classes_order=['A', 'D', 'H'],
)

# rank by RPS importance (primary metric) - most important group first
permutation_importance_results = permutation_importance_results.sort_values(
    "rps_importance_mean", ascending=False
).reset_index(drop=True)

print(f"\nGrouped permutation importance ({N_REPEATS} repeats per group, test set):")
print(permutation_importance_results.to_string(index=False))


from scipy import stats
from statsmodels.stats.multitest import multipletests

def add_significance_test(results_df, n_repeats=N_REPEATS):
    # one-sample t-test: is the mean importance significantly different from 0?
    standard_error = results_df["rps_importance_std"] / np.sqrt(n_repeats)
    t_statistic = results_df["rps_importance_mean"] / standard_error

    # 1 sided test p-value < 0.05 as standard
    results_df["p_value"] = 1 - stats.t.cdf(t_statistic, df=n_repeats - 1)
    results_df["significant_at_05_uncorrected"] = results_df["p_value"] < 0.05



    rejected, p_adjusted, _, _ = multipletests(results_df["p_value"], alpha=0.05, method="fdr_bh")
    results_df["p_value_fdr_adjusted"] = p_adjusted
    results_df["significant_at_05_fdr"] = rejected

    return results_df

permutation_importance_results = add_significance_test(permutation_importance_results)

permutation_importance_results["importance_pct_of_baseline"] = (
    permutation_importance_results["rps_importance_mean"]
    / permutation_importance_results["baseline_rps"] * 100
)

# deriving the significance floor empirically
noise_rows = permutation_importance_results[
    permutation_importance_results["feature_group"].str.startswith("random_noise_feature_")
]
if len(noise_rows) != N_NOISE_FEATURES:
    raise ValueError(
        f"expected {N_NOISE_FEATURES} noise control features in results, found "
        f"{len(noise_rows)} - make sure they were added to numeric_stat_columns BEFORE "
        f"the correlation clustering step."
    )
# mean alone tends to sit very close to zero once averaged over 10 columns  which would barely filter anything
# - adding a margin based on the noise features' own spread gives a more meaningful "how high does
# noise reasonably get" bar

NOISE_FLOOR_MARGIN_SD = 1  # number of noise-feature standard deviations above the mean to be 'significant'

noise_floor_std = noise_rows["importance_pct_of_baseline"].std(ddof=1)
PRACTICAL_EFFECT_FLOOR_PCT = (
    noise_rows["importance_pct_of_baseline"].mean() + NOISE_FLOOR_MARGIN_SD * noise_floor_std
)
print(f"\nEmpirically-derived practical effect-size floor "
      f"({N_NOISE_FEATURES} noise control features, mean +/- std): "
      f"{PRACTICAL_EFFECT_FLOOR_PCT:.4f}% +/- {noise_floor_std:.4f}% of baseline RPS")

permutation_importance_results["practically_important"] = (
    permutation_importance_results["significant_at_05_fdr"]
    & (permutation_importance_results["importance_pct_of_baseline"] > PRACTICAL_EFFECT_FLOOR_PCT)
)

permutation_importance_results.to_csv("permutation_importance_classifier.csv", index=False)

# ---------------------------------------------------------------------------------------------------------
# Q: grouped RFECV (backward elimination)


from sklearn.model_selection import TimeSeriesSplit

RFECV_RANDOM_STATE = 123
RFECV_N_SPLITS = 5


def build_rf_classifier():
    #Fresh, unfitted classifier with the same hyperparameters as classifier_pipeline's model step
    return RandomForestClassifier(
        n_estimators=502,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=5,
        max_features=0.5,
        min_impurity_decrease=0.005,
        bootstrap=True,
        max_samples=0.5,
        criterion='entropy',
        class_weight="balanced",
        random_state=RFECV_RANDOM_STATE,
        n_jobs=-1,
    )


def build_pipeline_for_groups(current_groups):
    #Builds a fresh (unfitted) preprocessing+model pipeline containing only the raw columns
    # belonging to the groups currently in play.
    current_numeric_cols = []
    current_team_cols = []
    for group in current_groups:
        if group in (["home_team"], ["away_team"]):
            current_team_cols.append(group[0])
        else:
            current_numeric_cols.extend(group)

    transformers = [("numeric_stats", "passthrough", current_numeric_cols)]
    if current_team_cols:
        transformers.append(("team_names", OneHotEncoder(handle_unknown="ignore"), current_team_cols))

    current_preprocessing = ColumnTransformer(transformers=transformers)
    current_pipeline = Pipeline(steps=[
        ("preprocessing", current_preprocessing),
        ("model", build_rf_classifier()),
    ])
    return current_pipeline, current_team_cols


def get_group_importance(output_name_to_importance, group, current_team_cols):
    #Sums the MDI importance of every output column belonging to a single group.
    if group in (["home_team"], ["away_team"]) and group[0] in current_team_cols:
        prefix = f"team_names__{group[0]}_"
        total = 0.0
        for name, imp in output_name_to_importance.items():
            if name.startswith(prefix):
                total += imp
        return total
    else:
        total = 0.0
        for col in group:
            key = f"numeric_stats__{col}"
            total += output_name_to_importance.get(key, 0.0)
        return total


def cv_score_for_groups(current_groups):
    #Runs TimeSeriesSplit CV, refitting a fresh pipeline per fold, and returns per-fold RPS
    # scores for the current group set.
    tscv = TimeSeriesSplit(n_splits=RFECV_N_SPLITS)
    fold_rps = []
    for train_idx, val_idx in tscv.split(training_input):
        fold_train_X = training_input.iloc[train_idx]
        fold_train_y = classifier_training_answers.iloc[train_idx]
        fold_val_X = training_input.iloc[val_idx]
        fold_val_y = classifier_training_answers.iloc[val_idx]

        fold_pipeline, _ = build_pipeline_for_groups(current_groups)
        fold_pipeline.fit(fold_train_X, fold_train_y)
        fold_proba = fold_pipeline.predict_proba(fold_val_X)
        fold_rps.append(rps_score(fold_val_y.tolist(), fold_proba, classes_order=['A', 'D', 'H']))

    return np.array(fold_rps)


# candidate groups for RFECV: Q1's permutation_groups, minus the 10 noise-control columns
rfecv_candidate_groups = [
    g for g in permutation_groups
    if not (len(g) == 1 and g[0].startswith("random_noise_feature_"))
]

print(f"\nStarting grouped RFECV with {len(rfecv_candidate_groups)} candidate groups "
      f"(noise-control groups excluded).")

current_groups = list(rfecv_candidate_groups)
rfecv_results = []

step = 0
while len(current_groups) >= 1:
    step += 1
    fold_rps = cv_score_for_groups(current_groups)
    cv_mean = fold_rps.mean()
    cv_std = fold_rps.std(ddof=1) if len(fold_rps) > 1 else 0.0
    cv_se = cv_std / np.sqrt(RFECV_N_SPLITS)

    print(f"Step {step}: {len(current_groups)} group(s) remaining, CV RPS = {cv_mean:.4f} "
          f"(+/- SE {cv_se:.4f})")

    rfecv_results.append({
        "step": step,
        "n_groups": len(current_groups),
        "cv_rps_mean": cv_mean,
        "cv_rps_std": cv_std,
        "cv_rps_se": cv_se,
        "groups_present": [", ".join(g) for g in current_groups],
    })

    if len(current_groups) == 1:
        break  # nothing left to eliminate

    # fit once on the FULL training set purely to extract MDI importance for the elimination decision
    importance_pipeline, importance_team_cols = build_pipeline_for_groups(current_groups)
    importance_pipeline.fit(training_input, classifier_training_answers)
    output_names = importance_pipeline.named_steps["preprocessing"].get_feature_names_out()
    importances = importance_pipeline.named_steps["model"].feature_importances_
    output_name_to_importance = dict(zip(output_names, importances))

    group_importances = [
        get_group_importance(output_name_to_importance, group, importance_team_cols)
        for group in current_groups
    ]

    least_important_idx = int(np.argmin(group_importances))
    eliminated_group = current_groups.pop(least_important_idx)
    print(f"   Eliminated: {', '.join(eliminated_group)} "
          f"(summed MDI importance = {group_importances[least_important_idx]:.5f})")

rfecv_results_df = pd.DataFrame(rfecv_results)
rfecv_results_df.to_csv("rfecv_classifier_results.csv", index=False)

# --- selection rules ---
best_row = rfecv_results_df.loc[rfecv_results_df["cv_rps_mean"].idxmin()]
best_score = best_row["cv_rps_mean"]
best_se = best_row["cv_rps_se"]

within_one_se = rfecv_results_df[rfecv_results_df["cv_rps_mean"] <= best_score + best_se]
one_se_row = within_one_se.loc[within_one_se["n_groups"].idxmin()]

print(f"\nSimple best: {int(best_row['n_groups'])} group(s), CV RPS = {best_score:.4f}")
print(f"1-SE rule:   {int(one_se_row['n_groups'])} group(s), CV RPS = {one_se_row['cv_rps_mean']:.4f} "
      f"(within {best_score + best_se:.4f} band)")

# --- plot: CV RPS vs number of groups remaining ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.errorbar(rfecv_results_df["n_groups"], rfecv_results_df["cv_rps_mean"],
            yerr=rfecv_results_df["cv_rps_se"], marker="o", markersize=3, linewidth=1)

ax.axvline(x=best_row["n_groups"], color="green", linestyle="--",
           label=f"Best ({int(best_row['n_groups'])} groups)")

ax.axvline(x=one_se_row["n_groups"], color="orange", linestyle="--",
           label=f"1-SE ({int(one_se_row['n_groups'])} groups)")

ax.set_xlabel("Number of groups remaining")
ax.set_ylabel("CV RPS (TimeSeriesSplit, lower is better)")
ax.set_title("Grouped RFECV: CV RPS vs. number of feature groups")
ax.invert_xaxis()  # reads left-to-right as elimination progresses (all groups -> 1 group)
ax.legend()
fig.tight_layout()
fig.savefig("rfecv_classifier_curve.png", dpi=200)
plt.close(fig)

print("\nSaved elimination path to rfecv_classifier_results.csv and curve to rfecv_classifier_curve.png")


