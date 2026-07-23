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
import matplotlib.pyplot as plt


from sklearn.metrics import classification_report

#---------------------------------------------------------------------------------------------------------
# data processing: load in csv, make sure it can be read, Sort fixtures so that they are in chronological
# order, break up csv into appropriate columns that can be fed into the pipeline/model.

dataset = "Fotmob_Dataset/model_input.csv"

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



# #---------------------------------------------------------------------------------------------------------
# # preprocessing: passthrough numeric stats, one-hot encode team names
#
# preprocessing = ColumnTransformer(transformers=[
#     ("numeric_stats", "passthrough", numeric_stat_columns),
#     ("team_names", OneHotEncoder(handle_unknown="ignore"), team_name_columns),
# ])
#
# #---------------------------------------------------------------------------------------------------------
# # Best configuration found via multi-seed RandomizedSearchCV robustness check.
# # (seed 123, rank 1: CV RPS 0.2162, Test RPS 0.2225)
#
# classifier_pipeline = Pipeline(steps=[
#     ("preprocessing", preprocessing),
#     ("model", RandomForestClassifier(
#         n_estimators=502,
#         max_depth=5,
#         min_samples_split=2,
#         min_samples_leaf=5,
#         max_features=0.5,
#         min_impurity_decrease=0.005,
#         bootstrap=True,
#         max_samples=0.5,
#         criterion='entropy',
#         class_weight="balanced",   # accounts for uneven numbers of H/D/A results
#         random_state=123,           # makes results reproducible
#         n_jobs=-1,                 # use all available CPU cores
#     )),
# ])
#
# #---------------------------------------------------------------------------------------------------------
# # RPS calculation as a function
#
# def rps_score(y_true, y_proba, classes_order):
#     """
#     y_true: array of true labels (strings, e.g. 'H','D','A')
#     y_proba: predicted probability matrix, columns ordered per classes_order
#     classes_order: the class order used by the model (e.g. estimator.classes_)
#     """
#     class_to_onehot = {}
#     for idx, cls in enumerate(classes_order):
#         vec = [0] * len(classes_order)
#         vec[idx] = 1
#         class_to_onehot[cls] = vec
#
#     k = len(classes_order)
#     rps_list = []
#     for true_label, probs in zip(y_true, y_proba):
#         actual = class_to_onehot[true_label]
#         cum_pred, cum_actual, total = 0, 0, 0
#         for n in range(k):
#             cum_pred += probs[n]
#             cum_actual += actual[n]
#             total += (cum_pred - cum_actual) ** 2
#         rps_list.append(total / (k - 1))
#
#     return np.mean(rps_list)
#
# #---------------------------------------------------------------------------------------------------------
# # fit the final model directly - no search involved
#
# classifier_pipeline.fit(training_input, classifier_training_answers)
#
# # predictions on test set
# classifier_predicted_result = classifier_pipeline.predict(test_input)
# test_prob_dist = classifier_pipeline.predict_proba(test_input)
#
# # predictions on training set (for overfitting check)
# train_prob_dist = classifier_pipeline.predict_proba(training_input)

#---------------------------------------------------------------------------------------------------------
# evaluation

# # confirm class order matches what rps_score expects
# model_classes = classifier_pipeline.named_steps['model'].classes_
# print("Model classes_ order:", model_classes)
#
# train_rps = rps_score(classifier_training_answers.tolist(), train_prob_dist, classes_order=['A', 'D', 'H'])
# test_rps = rps_score(classifier_test_answers.tolist(), test_prob_dist, classes_order=['A', 'D', 'H'])
#
# classifier_report = classification_report(classifier_test_answers, classifier_predicted_result)
# print("Classifier Report:", classifier_report, sep="\n")
#
# print(f"Train RPS: {train_rps:.4f}")
# print(f"Test RPS:  {test_rps:.4f}")