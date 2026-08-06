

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
# distance or less are assigned the same cluster id.  This is an array of ids
cluster_ids = hierarchy.fcluster(linkage_matrix, t=distance_threshold, criterion="distance")


# dict that holds correlated groups - each with an associated id
feature_clusters = {}

# zips feature names with cluster id and stores in feature_clusters dict
for feature_name, cluster_id in zip(numeric_stat_columns, cluster_ids):
    feature_clusters.setdefault(cluster_id, []).append(feature_name)

# sorts columns into correlated groups or single standalone columns

# this is a list of lists where each list contains a set of correleated features
correlated_groups = []

# this is a list of the column name titles of standalone numeric features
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

# ------------------------------------------------------------------------------------------

# permutation importance

# This combines the relevant permuatation importance groups into a tuple where each element is a list of lists
permutation_groups = (
    correlated_groups
    + [[feature] for feature in standalone_numeric_features]
    + [["home_team"], ["away_team"]]
)

# prints final groups that are input into permutation importance functionality
print("\nFinal permutation-importance groups:")
for group in permutation_groups:
    print(f"  {group}")

#---------------------------------------------------------------------------------------------------------
# preprocessing: passthrough numeric stats, ordinal-encode team names


preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", "passthrough", numeric_stat_columns),
    ("team_names", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), team_name_columns),
])

#---------------------------------------------------------------------------------------------------------
# Recurrence-selected configuration (pi-ratings dataset, base+pi-ratings comparison run).
# Three configs tied at 4/30 recurrences across model-seed/search-seed checks; this one won
# on mean CV RPS (0.2100) and also had the best mean D recall of the three tied candidates.

classifier_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", XGBClassifier(
        n_estimators=226,
        max_depth=3,
        learning_rate=0.0174,
        subsample=0.5,
        colsample_bytree=0.9,
        min_child_weight=7,
        gamma=0.1,
        reg_alpha=0.5,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=3,
        random_state=42,
        n_jobs=1,
    )),
])

#------------------------------------------------------------------------------------------------------
# defining RPS score function
def rps_score(y_true, y_proba, classes_order):
    '''

    :param y_true: is a list of the true labels of the predicted labels held in y_proba

    :param y_proba: is a list of lists. The interior lists contain a prob. distribution associated with
    each class

    :param classes_order: holds the order of classes associated with the numbers held in y_proba

    :return: returns a list of the RPS score of the input data
    '''


    # will hold a one-hot vector for each class label
    class_to_onehot = {}

    # loop through class labels ('A', 'D', 'H) to create a one-hot-vector correlating to that match outcome
    for idx, cls in enumerate(classes_order):

        # start with an all-zero vector, one slot per class
        vec = [0] * len(classes_order)
        # set this class's own slot to 1 i.e. [1 0 0]
        vec[idx] = 1
        # store the finished one-hot vector under its class label in the class_to_onehot dict
        class_to_onehot[cls] = vec

    # number of classes (3, for H/D/A)
    k = len(classes_order)

    # will hold one RPS value per match
    rps_list = []

    # pair each match's true result with its predicted probabilities
    # note -  zip just allows you to loop through multiple variables (y_true and y_prob) in a single loop
    for true_label, probs in zip(y_true, y_proba):

        # obtains the one-hot vector for this match's true result and stores it in the variable 'actual'
        actual = class_to_onehot[true_label]

        # reset running totals for this match
        cum_pred, cum_actual, total = 0, 0, 0

        # loops through the classes in order and conducts relevant calcs for RPS calculation
        for n in range(k):

            # accumulate predicted probability mass so far
            cum_pred += probs[n]

            # accumulate actual outcome mass so far
            cum_actual += actual[n]

            # add the squared gap between the two running totals
            total += (cum_pred - cum_actual) ** 2

        # normalises this match's score and stores it in 'rps list'
        rps_list.append(total / (k - 1))

    # average RPS across every match passed in
    return np.mean(rps_list)
#-------------------------------------------------------------------------------------------------------

# fitting 'best' model to training data and outputting the associated results

# imports relevant module
from sklearn.utils.class_weight import compute_sample_weight

# produces vector of associated weights for each training answer label to ensure classes are balanced in
# the training set.
sample_weights = compute_sample_weight(class_weight="balanced", y=classifier_training_answers)


# trains model on designated training set using weighted sampling
classifier_pipeline.fit(
    training_input, classifier_training_answers,
    model__sample_weight=sample_weights,
)

# associated probability distribution from predictions on test set
test_prob_dist = classifier_pipeline.predict_proba(test_input)

# predicted result from test input data
classifier_predicted_result = classifier_pipeline.predict(test_input)

# associated probability distribution from predictions on training set (for overfitting check)
train_prob_dist = classifier_pipeline.predict_proba(training_input)


classes_order_encoded = [0, 1, 2]  # A, D, H

# produces train RPS score
train_rps = rps_score(classifier_training_answers.tolist(), train_prob_dist, classes_order=classes_order_encoded)

# produces test RPS score
test_rps = rps_score(classifier_test_answers.tolist(), test_prob_dist, classes_order=classes_order_encoded)

# Generates classifier report for model being fitted
classifier_report = classification_report(
    classifier_test_answers, classifier_predicted_result,
    target_names=label_encoder.inverse_transform([0, 1, 2]),
)

# printing classifier report
print("Classifier Report:", classifier_report, sep="\n")

# printing RPS values
print(f"Train RPS: {train_rps:.4f}")
print(f"Test RPS:  {test_rps:.4f}")






