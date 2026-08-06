

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from xgboost import XGBClassifier

from scipy.stats import spearmanr
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report

#----------------------------------------------------------------------------------------------------------

# read in data

# read in dataset path
dataset = "Fotmob_Dataset/model_input_full_features_with_pi_ratings.csv"

# this holds the actual dataset of 5 seasons
match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])

# this converts the date column into YYYY-MM-DD format
match_data["date"] = pd.to_datetime(match_data["date"], format="%Y-%m-%d")

# this sorts the matches by date so that they appear in the dataset chronologically. It also resets the
# original index associated with each row in favor of this new chronological index via .reset_index(drop=True)
match_data = match_data.sort_values("date").reset_index(drop=True)

# writes the name of the target variable into a variable named "classifier output column". This allows for
# the dataset to be parsed in the format dataset[classifier_output_column]
classifier_output_column = "full_time_result"

excluded_columns = [
    "home_score", "away_score", "full_time_result", "season", "match_id", "date",
    "is_matchweek1",
    "home_sentiment_vader", "away_sentiment_vader",
    "home_sentiment_llm", "away_sentiment_llm",
]

# creating team name list variable for later ordinal encoding
team_name_columns = ["home_team", "away_team"]


# adding the relevant feature column labels into a list
feature_columns = []

for idx, col in enumerate(match_data.columns):
    if col not in excluded_columns:
        feature_columns.append(col)

# creating a list of the numeric stat column names i.e. feature column names other than team name
numeric_stat_columns = []

for numeric_col in feature_columns:
    if numeric_col not in team_name_columns:
        numeric_stat_columns.append(numeric_col)

# removing rows that contain ineligible data in the feature columns
initial_rows = len(match_data)
match_data = match_data.dropna(subset=numeric_stat_columns).reset_index(drop=True)
rows_removed = initial_rows - len(match_data)

print(f"Removed {rows_removed} matches with incomplete rolling-average history "
      f"(each team's first match in the dataset, before any prior-form data "
      f"exists). {len(match_data)} matches remain.")


# creating the separation point for the train-test split
separation_point = int(len(match_data) * 0.8)

# creating a copy of the feature data columns
feature_data = match_data[feature_columns].copy()

# creating a copy of the match results column: H, D or A
match_results = match_data[classifier_output_column].copy()

# creating the training data
training_input = feature_data[:separation_point]

# creating the testing data
test_input = feature_data[separation_point:]

# creating the training answers
classifier_training_answers = match_results[:separation_point]

# creating the test answers
classifier_test_answers = match_results[separation_point:]
#---------------------------------------------------------------------------------------------------------

# creating a label encoder object
label_encoder = LabelEncoder()

# assigns a mapping (0, 1, 2) to the values (A, D, H) contained in the training answers
label_encoder.fit(classifier_training_answers)

# transforms the data labels A, D, H on the training data into numerical labels 0, 1, 2
classifier_training_answers = label_encoder.transform(classifier_training_answers)
classifier_test_answers = label_encoder.transform(classifier_test_answers)

# create dict to print label mapping
label_mapping = dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))
print("Label encoding mapping:", label_mapping)

#-------------------------------------------------------------------------------------------------

# creating noise columns for significance floor determination
N_NOISE_FEATURES = 10

# creating seeded random number generator for noise column creation
noise_rng = np.random.default_rng(0)

# redefining to make sure feature set remains untouched
training_input = training_input.copy()
test_input = test_input.copy()

# for loop that creates column names for the 10 random noise columns that are added to the feature set
noise_feature_names = [f"random_noise_feature_{i}" for i in range(1, N_NOISE_FEATURES + 1)]

# creates 'N_NOISE_FEATURES' noisy columns for each row of data that exists in the training input
train_noise_values = noise_rng.normal(size=(len(training_input), N_NOISE_FEATURES))

# creates 'N_NOISE_FEATURES' noisy columns for each row of data that exists in the test input
test_noise_values = noise_rng.normal(size=(len(test_input), N_NOISE_FEATURES))

# loops through list of noise feature column names
for i, noise_col in enumerate(noise_feature_names):

    # adds ith  column of all rows in the noisy training data
    training_input[noise_col] = train_noise_values[:, i]

    # adds ith column of all rows in the noisy test data
    test_input[noise_col] = test_noise_values[:, i]

    # adds noisy column name to numeric data column name list
    numeric_stat_columns.append(noise_col)

#----------------------------------------------------------------------------------------------
# correlation clustering: identify groups of correlated numeric features

# key definitions

# to be grouped together in ward-hierarchical clustering features must have a minimum correlation of 0.7
correlation_threshold = 0.7

# 'distance' measure for the actual clustering function
distance_threshold = 1 - correlation_threshold

# carries out spearman correlation on the numeric stat columns from the dataset
correlation_result = spearmanr(training_input[numeric_stat_columns])

# pulls the actual correlation numbers from the above variable as an n x n numpy array
corr_matrix = correlation_result.correlation

# safety net for rest of code - without this code,if two columns are passed in the code breaks as the
# subsequent code expects a matrix from this step
if len(numeric_stat_columns) == 2:
    corr_matrix = np.array([[1.0, corr_matrix], [corr_matrix, 1.0]])

# force exact symmetry in the matrix and makes the values on the diagonal equal to 1 (since every feature
# should correlate perfectly with itself)
corr_matrix = (corr_matrix + corr_matrix.T) / 2
np.fill_diagonal(corr_matrix, 1.0)

# calculates actual 'distance' between each feature
distance_matrix = 1 - np.abs(corr_matrix)

# Ward hierarchical clustering on the condensed form of the distance matrix. Since 'distance_matrix' is
# completely symmetrical and the diagonal only contains zeros, square form allows ward hierarchical
# clustering to be done on just the upper right triangle of the 'distance_matrix'. False skips symmetrical
# validation
condensed_distance = squareform(distance_matrix, checks=False)

# This is a record of cluster merge history of the form: [ cluster_1_id, cluster_2_id, distance, num_original_features_in_new_cluster ]
linkage_matrix = hierarchy.ward(condensed_distance)  # record of merge history

#------------------------------------------------------------------------------------------------------
# dendrogram logic - shows which groups are highly correlated


# creates subplot figure (width, height)
fig, ax = plt.subplots(figsize=(12, 6))

# dendrogram visualization call. color_threshold colours the groups that are above the required correlation
# threshold of 0.7
dendro = hierarchy.dendrogram(linkage_matrix, labels=numeric_stat_columns, ax=ax, leaf_rotation=90,
                     color_threshold=distance_threshold)

# creates a dotted line at correlation threshold
ax.axhline(y=distance_threshold, color="grey", linestyle="--", linewidth=1)

# sets title
ax.set_title("Hierarchical clustering of numeric features (Spearman correlation distance) - XGBoost")

# sets y label
ax.set_ylabel("Distance (1 - |Spearman r|)")

# closes subplot
fig.tight_layout()

# saves dendrogram to a png
fig.savefig("xgboost_feature_correlation_dendrogram.png", dpi=200)

# closes figure
plt.close(fig)

# makes it so that correlated groups are close to each other so graph is cleaner
leaf_order = dendro["leaves"]


# ------------------------------------------------------------------------------------------------------
# heatmap logic

# re-indexes matrix to match dendrogram order -
ordered_corr_matrix = corr_matrix[np.ix_(leaf_order, leaf_order)]

# creates a list of column names using numeric_stat_columns["column name"] in the same order as dendrogram
ordered_labels = [numeric_stat_columns[i] for i in leaf_order]

# heatmap creation

# creates figure (width, height)
fig, ax = plt.subplots(figsize=(10, 8))

# creates heatmap based on spearman correlation held in ordered_corr_matrix
im = ax.imshow(ordered_corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)

# sets up places for labels to be implemented on the x axis
ax.set_xticks(range(len(ordered_labels)))

# sets up places for labels to be implemented on the y axis
ax.set_yticks(range(len(ordered_labels)))

# sets x axis labels
ax.set_xticklabels(ordered_labels, rotation=90, fontsize=6)

# sets y axis labels
ax.set_yticklabels(ordered_labels, fontsize=6)

# adds colour to the legend strip
fig.colorbar(im, ax=ax, label="Spearman correlation")


# sets title
ax.set_title("Correlation matrix - numeric rolling-average features (XGBoost)")

# sorts layout
fig.tight_layout()

# saves figure to a png
fig.savefig("feature_correlation_heatmap_xgb.png", dpi=200)

# closes subplot
plt.close(fig)

# cuts the clustering at a distance of (1 - correlation_threshold). Any features that merged at that
# distance or less are assigned the same cluster id
cluster_ids = hierarchy.fcluster(linkage_matrix, t=distance_threshold, criterion="distance")


# dict that holds correlated groups - each with an associated id
feature_clusters = {}

# zips feature names with cluster id and stores in feature_clusters dict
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
      f"{len(standalone_numeric_features)} standalone numeric feature(s). "
      f"{len(standalone_numeric_features) - N_NOISE_FEATURES}, excluding the noise columns")




