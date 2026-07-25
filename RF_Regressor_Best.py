# load in the relevant packages

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report
)


from scipy.stats import spearmanr
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import classification_report

#---------------------------------------------------------------------------------------------------------
# data processing: load in csv, make sure it can be read, sort fixtures so that they are in chronological
# order, break up csv into appropriate columns that can be fed into the pipeline/model.

dataset = "Fotmob_Dataset/model_input.csv"

# load csv. The date column is assumed to be sorted in chronological order already
match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])

# Ensure date column is datetime data type for appropriate chronological sorting
match_data["date"] = pd.to_datetime(match_data["date"], format="%d/%m/%Y")

# Sort matches by chronological order. Makes sure index is in line with this chronological ordering.
match_data = match_data.sort_values("date").reset_index(drop=True)

match_data["goal_difference"] = match_data["home_score"] - match_data["away_score"]
regressor_output_column = "goal_difference"

# Decide which columns are features vs which must be excluded
excluded_columns = ["home_score", "away_score", "full_time_result", "season", "match_id", "date",
                    "goal_difference"]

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
goal_differences = match_data[regressor_output_column].copy()
actual_results = match_data["full_time_result"].copy()   # true H/D/A labels, for classification-report comparison

# split data into training and testing set. 80/20 split
separation_point = int(len(match_data) * 0.8)

training_input = feature_data[:separation_point]
test_input = feature_data[separation_point:]

regressor_training_answers = goal_differences[:separation_point]
regressor_test_answers = goal_differences[separation_point:]

test_actual_results = actual_results[separation_point:]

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
fig.savefig("regression_feature_correlation_dendrogram.png", dpi=200)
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
fig.savefig("regression_feature_correlation_heatmap.png", dpi=200)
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
# threshold rule: converts a predicted (continuous) goal difference into an H/D/A category,
# so this can be compared against the classifier via a classification report

def goal_difference_to_result(predicted_difference):
    if predicted_difference > 0.5:
        return "H"
    elif predicted_difference < -0.5:
        return "A"
    return "D"

#---------------------------------------------------------------------------------------------------------
# Best configuration found via multi-seed RandomizedSearchCV robustness check.
# (search seed 7, rank 1: CV MSE 3.3226, Test R2 0.0548)

regressor_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", RandomForestRegressor(
        n_estimators=449,
        max_depth=7, # 7 is actual value, 3 is the overregualrized version
        min_samples_split=14,
        min_samples_leaf=5, # 5 is actual value, 25 is the overregualrized version
        max_features='log2',
        min_impurity_decrease=0.005,
        bootstrap=True,
        max_samples=None,
        criterion='squared_error',
        random_state=42,           # makes results reproducible
        n_jobs=-1,                 # use all available CPU cores
    )),
])

#---------------------------------------------------------------------------------------------------------
# fit the final model directly - no search involved

regressor_pipeline.fit(training_input, regressor_training_answers)

# predictions on test set
regressor_test_predictions = regressor_pipeline.predict(test_input)

# predictions on training set (for overfitting check)
regressor_train_predictions = regressor_pipeline.predict(training_input)

#---------------------------------------------------------------------------------------------------------
# evaluation: regression metrics

train_mse = mean_squared_error(regressor_training_answers, regressor_train_predictions)
train_rmse = train_mse ** 0.5
train_mae = mean_absolute_error(regressor_training_answers, regressor_train_predictions)
train_r2 = r2_score(regressor_training_answers, regressor_train_predictions)

test_mse = mean_squared_error(regressor_test_answers, regressor_test_predictions)
test_rmse = test_mse ** 0.5
test_mae = mean_absolute_error(regressor_test_answers, regressor_test_predictions)
test_r2 = r2_score(regressor_test_answers, regressor_test_predictions)

baseline_prediction = regressor_training_answers.mean()

# predict the mean goal difference value for every match in both sets
baseline_train_predictions = [baseline_prediction] * len(regressor_training_answers)
baseline_test_predictions = [baseline_prediction] * len(regressor_test_answers)

baseline_train_mse = mean_squared_error(regressor_training_answers, baseline_train_predictions)
baseline_train_rmse = baseline_train_mse ** 0.5
baseline_train_mae = mean_absolute_error(regressor_training_answers, baseline_train_predictions)
baseline_train_r2 = r2_score(regressor_training_answers, baseline_train_predictions)

baseline_test_mse = mean_squared_error(regressor_test_answers, baseline_test_predictions)
baseline_test_rmse = baseline_test_mse ** 0.5
baseline_test_mae = mean_absolute_error(regressor_test_answers, baseline_test_predictions)
baseline_test_r2 = r2_score(regressor_test_answers, baseline_test_predictions)


print(f"Train MSE: {train_mse:.4f}, Train RMSE: {train_rmse:.4f}, "
      f"Train MAE: {train_mae:.4f}, Train R2: {train_r2:.4f}")
print(f"Test MSE:  {test_mse:.4f}, Test RMSE:  {test_rmse:.4f}, "
      f"Test MAE:  {test_mae:.4f}, Test R2:  {test_r2:.4f}")
print(f"Baseline Train MSE: {baseline_train_mse:.4f}, Train RMSE: {baseline_train_rmse:.4f}, "
      f"Train MAE: {baseline_train_mae:.4f}, Train R2: {baseline_train_r2:.4f}")
print(f"Baseline Test MSE:  {baseline_test_mse:.4f}, Test RMSE:  {baseline_test_rmse:.4f}, "
      f"Test MAE:  {baseline_test_mae:.4f}, Test R2:  {baseline_test_r2:.4f}")
#---------------------------------------------------------------------------------------------------------
# evaluation: classification-report-style comparison, via the threshold rule

test_predicted_results = [goal_difference_to_result(pred) for pred in regressor_test_predictions]

regressor_classification_report = classification_report(test_actual_results, test_predicted_results)
print("Classification Report (via threshold rule):", regressor_classification_report, sep="\n")

#-----------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------
# grouped permutation importance (regressor version: MSE as primary metric, R2 as secondary

N_REPEATS = 50          # more repeats -> more stable estimate, at linear extra cost
RANDOM_STATE = 42

def grouped_permutation_importance_regressor(pipeline, X, y_true, groups,
                                              n_repeats=N_REPEATS, random_state=RANDOM_STATE):
    """
    pipeline: fitted sklearn Pipeline (preprocessing + regressor)
    X:        test features, as a DataFrame with the ORIGINAL (pre-encoding) columns
    y_true:   test target (regressor_test_answers, i.e. goal_difference)
    groups:   list of column-name lists - each inner list is shuffled together as one unit
    """
    rng = np.random.default_rng(random_state)
    n_rows = len(X)

    baseline_preds = pipeline.predict(X)
    baseline_mse = mean_squared_error(y_true, baseline_preds)
    baseline_r2 = r2_score(y_true, baseline_preds)

    results = []
    for group in groups:
        repeat_mse = []
        repeat_r2 = []
        for _ in range(n_repeats):
            shuffle_idx = rng.permutation(n_rows)
            X_shuffled = X.copy()
            X_shuffled.loc[:, group] = X.loc[:, group].values[shuffle_idx]

            shuffled_preds = pipeline.predict(X_shuffled)
            repeat_mse.append(mean_squared_error(y_true, shuffled_preds))
            repeat_r2.append(r2_score(y_true, shuffled_preds))

        repeat_mse = np.array(repeat_mse)
        repeat_r2 = np.array(repeat_r2)

        results.append({
            "feature_group": ", ".join(group),
            "n_features_in_group": len(group),
            "baseline_mse": baseline_mse,
            "mean_shuffled_mse": repeat_mse.mean(),
            "mse_importance_mean": repeat_mse.mean() - baseline_mse,
            "mse_importance_std": repeat_mse.std(ddof=1),
            "baseline_r2": baseline_r2,
            "mean_shuffled_r2": repeat_r2.mean(),
            "r2_importance_mean": baseline_r2 - repeat_r2.mean(),
            "r2_importance_std": repeat_r2.std(ddof=1),
        })

    return pd.DataFrame(results)

permutation_importance_results = grouped_permutation_importance_regressor(
    pipeline=regressor_pipeline,
    X=test_input,
    y_true=regressor_test_answers,
    groups=permutation_groups,
)

permutation_importance_results = permutation_importance_results.sort_values(
    "mse_importance_mean", ascending=False
).reset_index(drop=True)

print(f"\nGrouped permutation importance ({N_REPEATS} repeats per group, test set):")
print(permutation_importance_results.to_string(index=False))

def add_significance_test(results_df, n_repeats=N_REPEATS):
    standard_error = results_df["mse_importance_std"] / np.sqrt(n_repeats)
    t_statistic = results_df["mse_importance_mean"] / standard_error
    results_df["p_value"] = 1 - stats.t.cdf(t_statistic, df=n_repeats - 1)
    results_df["significant_at_05_uncorrected"] = results_df["p_value"] < 0.05

    rejected, p_adjusted, _, _ = multipletests(results_df["p_value"], alpha=0.05, method="fdr_bh")
    results_df["p_value_fdr_adjusted"] = p_adjusted
    results_df["significant_at_05_fdr"] = rejected

    return results_df

permutation_importance_results = add_significance_test(permutation_importance_results)

permutation_importance_results["importance_pct_of_baseline"] = (
    permutation_importance_results["mse_importance_mean"]
    / permutation_importance_results["baseline_mse"] * 100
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
      f"{PRACTICAL_EFFECT_FLOOR_PCT:.4f}% +/- {noise_floor_std:.4f}% of baseline MSE")

permutation_importance_results["practically_important"] = (
    permutation_importance_results["significant_at_05_fdr"]
    & (permutation_importance_results["importance_pct_of_baseline"] > PRACTICAL_EFFECT_FLOOR_PCT)
)

permutation_importance_results.to_csv("regression_permutation_importance.csv", index=False)