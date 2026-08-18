import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression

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

# home_team and away_team are excluded entirely here
excluded_columns = [
    "home_score", "away_score", "full_time_result", "season", "match_id", "date",
    "is_matchweek1",
    "home_sentiment_vader", "away_sentiment_vader",
    "home_sentiment_llm", "away_sentiment_llm",
    "home_team", "away_team",
]

# adding the relevant feature column labels into a list. Since team names are excluded above, every
# remaining column is numeric - there is no separate numeric_stat_columns/team_name_columns split needed
# for this model, unlike the RF/XGBoost versions of this script
feature_columns = []

for idx, col in enumerate(match_data.columns):
    if col not in excluded_columns:
        feature_columns.append(col)

# numeric_stat_columns is just feature_columns here (kept as its own name to minimise other changes
# needed against the RF/XGBoost version of this script)
numeric_stat_columns = list(feature_columns)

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

classes_order = ['A', 'D', 'H']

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
#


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
ax.set_title("Hierarchical clustering of numeric features (Spearman correlation distance) - Logistic Regression")

# sets y label
ax.set_ylabel("Distance (1 - |Spearman r|)")

# closes subplot
fig.tight_layout()

# saves dendrogram to a png
fig.savefig("logreg_feature_correlation_dendrogram.png", dpi=200)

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
ax.set_title("Correlation matrix - numeric rolling-average features (Logistic Regression)")

# sorts layout
fig.tight_layout()

# saves figure to a png
fig.savefig("feature_correlation_heatmap_logreg.png", dpi=200)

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

# This combines the relevant permutation importance groups into a tuple where each element is a list of
# lists. Unlike the RF/XGBoost version, there is no [["home_team"], ["away_team"]] appended here, since
# team identity was excluded from this model's feature set entirely rather than encoded
permutation_groups = (
    correlated_groups
    + [[feature] for feature in standalone_numeric_features]
)

# prints final groups that are input into permutation importance functionality
print("\nFinal permutation-importance groups:")
for group in permutation_groups:
    print(f"  {group}")


# writing just the correlated groups to a csv
import csv

# creating intial csv for correlated groups and writing header
with open("logreg_correlated_groups.csv", 'w', newline = '') as f:
    writer = csv.writer(f)
    writer.writerow(["Correlated Group", "Group Size"])

# writing groups to CSV using for loop
for group in permutation_groups:
    if len(group) > 1:

        with open("logreg_correlated_groups.csv", 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([group, len(group)])
#---------------------------------------------------------------------------------------------------------
# preprocessing: RobustScaler on every numeric feature column

preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", RobustScaler(), numeric_stat_columns),
])

#---------------------------------------------------------------------------------------------------------
# Recurrence-selected configuration (base feature set).

classifier_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", LogisticRegression(
        C=0.056605,
        l1_ratio=0.765096,
        solver="saga",
        tol=1e-3,
        max_iter=10000,
        class_weight="balanced",
        random_state=42,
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


# trains model on designated training set
classifier_pipeline.fit(training_input, classifier_training_answers)

# associated probability distribution from predictions on test set
test_prob_dist = classifier_pipeline.predict_proba(test_input)

# predicted result from test input data
classifier_predicted_result = classifier_pipeline.predict(test_input)

# associated probability distribution from predictions on training set (for overfitting check)
train_prob_dist = classifier_pipeline.predict_proba(training_input)

# confirms class order matches the hardcoded ['A', 'D', 'H'] assumption used throughout this script -
# LogisticRegression sorts string labels alphabetically, same as RandomForestClassifier
print("Logistic Regression classes_ order:", classifier_pipeline.named_steps["model"].classes_)

# produces train RPS score
train_rps = rps_score(classifier_training_answers.tolist(), train_prob_dist, classes_order=classes_order)

# produces test RPS score
test_rps = rps_score(classifier_test_answers.tolist(), test_prob_dist, classes_order=classes_order)

# Generates classifier report for model being fitted. No target_names needed - classifier_test_answers
# already holds the original 'A'/'D'/'H' string labels, unlike XGBoost's encoded-integer version
classifier_report = classification_report(classifier_test_answers, classifier_predicted_result)

# printing classifier report
print("Classifier Report:", classifier_report, sep="\n")

# printing RPS values
print(f"Train RPS: {train_rps:.4f}")
print(f"Test RPS:  {test_rps:.4f}")


#--------------------------------------------------------------------------------------------------------

# permutation importance

from sklearn.metrics import accuracy_score

N_REPEATS = 50          # more repeats -> more stable estimate, at linear extra cost
RANDOM_STATE = 42

def grouped_permutation_importance(pipeline, X, y_true, groups, classes_order,
                                    n_repeats=N_REPEATS, random_state=RANDOM_STATE):
    '''

    :param pipeline: pipeline containing model and data preprocessing
    :param X: contains input test data
    :param y_true: contains true labels of test data
    :param groups: list of lists - contains groups that are to be investigated/shuffled in perm. importance
    :param classes_order: this tells you the class order of the prob. dist (A, D, H)
    :param n_repeats: no. of times each group gets shuffled and rescored in perm. importance before averaging
    :param random_state: random state used for model
    :return: list of dictionaries corresponding to the groups shuffled in permutation importance
    '''

    # produces controlled randomness for permutation importance
    rng = np.random.default_rng(random_state)

    # converts actual test data labels into a list
    y_true_list = list(y_true)

    # calculates length of input test data
    n_rows = len(X)

    # calculates baseline (unchanged dataset) probability distribution for test data fixtures
    baseline_proba = pipeline.predict_proba(X)

    # calculates baseline rps score for test data fixtures
    baseline_rps = rps_score(y_true_list, baseline_proba, classes_order=classes_order)

    # holds the baseline predicted labels. This takes the classes order array and indexes the correct label
    # based upon the largest predicted value in the probability distribution.

    # [np.argmax(baseline_proba, axis=1)] gets the largest index value of each row
    baseline_preds = np.array(classes_order)[np.argmax(baseline_proba, axis=1)]

    # calculates baseline accuracy by comparing true labels to baseline predictions
    baseline_accuracy = accuracy_score(y_true_list, baseline_preds)


    # conducting the permutation importance and subsequently storing the results
    results = []

    # looping through permutation importance groups
    for group in groups:


        # for each group we want to store the accuracy and RPS associated with each n_repeat and then
        # calculate the mean

        # stores repeat RPS
        repeat_rps = []

        # stores repeat accuracy
        repeat_accuracy = []

        # loop conducts accuracy and RPS calculation and stores it to a list 'n_repeat' times
        for _ in range(n_repeats):

            # creates a random reordering of the numbers 0 to 'n_rows'
            shuffle_idx = rng.permutation(n_rows)

            # creates a copy of the input feature set
            X_shuffled = X.copy()


            # shuffle every column in the group using the SAME index order, so their
            # mutual correlation structure survives the shuffle - only their relationship
            # to the target and to the rest of the features is broken

            # X.loc[:, group].values pulls out the columns in 'group' i.e. the ones that are being shuffled
            # .values converts them into a regular numpy array. [shuffle_idx] reorders this said array in
            # with the reordering defined above
            X_shuffled.loc[:, group] = X.loc[:, group].values[shuffle_idx]


            # calculated probability distribution of each fixture in test set when 'group' has been shuffled
            shuffled_proba = pipeline.predict_proba(X_shuffled)

            # calculates and appends repeat rps to the relevant list
            repeat_rps.append(rps_score(y_true_list, shuffled_proba, classes_order=classes_order))

            # predicts classes on test set after 'group' has been shuffled
            shuffled_preds = np.array(classes_order)[np.argmax(shuffled_proba, axis=1)]

            # calculates and appends repear accuracy to relevant list
            repeat_accuracy.append(accuracy_score(y_true_list, shuffled_preds))

        # converts repeat rps list into a numpy array
        repeat_rps = np.array(repeat_rps)

        # converts repeat accuracy list into a numpy array
        repeat_accuracy = np.array(repeat_accuracy)

        # appends dict of information to results list for a given permutation group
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
    # converts list of dicts into a pandas dataframe. Each key is now a column
    return pd.DataFrame(results)


# actually conducts the permutation importance
permutation_importance_results = grouped_permutation_importance(
    pipeline=classifier_pipeline,
    X=test_input,
    y_true=classifier_test_answers,
    groups=permutation_groups,
    classes_order=classes_order,
)


# sorts the permutation importance groups by RPS importance (primary metric)
permutation_importance_results = permutation_importance_results.sort_values(
    "rps_importance_mean", ascending=False
).reset_index(drop=True)

# printing output of permutation importance
#print(f"\nGrouped permutation importance ({N_REPEATS} repeats per group, test set):")

# prints the actual permutation importance results - not very clear
#print(permutation_importance_results.to_string(index=False))

#----------------------------------------------------------------------------------------------------------
# significance testing - ensures we can identify the features that are meaningfully important

from scipy import stats
from statsmodels.stats.multitest import multipletests

# conducting significance tests to determine whether calculated importance of groups is 'significant'
def add_significance_test(results_df, n_repeats=N_REPEATS):
    '''

    :param results_df: input pandas dataframe that holds permutation importance results
    :param n_repeats: number of repeats in permutation importance
    :return: returns dataframe with added column of significant(TRUE) or insignificant (FALSE)
    '''

    # one-sample t-test: is the mean importance significantly different from 0?

    # calculates standard error for all groups
    standard_error = results_df["rps_importance_std"] / np.sqrt(n_repeats)

    # Guard against exact zero variance
    zero_variance = standard_error == 0
    safe_standard_error = standard_error.where(~zero_variance, other=1.0)

    # tells you how many standard errors from 0 the rps importance for each group is
    t_statistic = results_df["rps_importance_mean"] / safe_standard_error

    # 1 sided test - only positive importance (shuffling hurt performance) is meaningful

    # computes a one tailed p-value using t-statistic
    p_value = 1 - stats.t.cdf(t_statistic, df=n_repeats - 1)
    p_value = np.where(
        zero_variance,
        np.where(results_df["rps_importance_mean"] > 0, 0.0, 1.0),
        p_value,
    )
    results_df["p_value"] = p_value

    # labels any feature group with a p-value less than 0.05 as false, under the column "significant at 05
    # uncorrected". uncorrected because if you run many tests at 5% a few groups that are insignificant
    # would come back as significant.
    results_df["significant_at_05_uncorrected"] = results_df["p_value"] < 0.05

    # runs Benjamini-Hocheberg Procedure to reduce prevalence of false positives.
    # rejected - True/False value, p_adjusted is the adjusted p-value, _, alphacSidac and alphacBonf
    rejected, p_adjusted, _, _ = multipletests(results_df["p_value"], alpha=0.05, method="fdr_bh")

    # assigns p-value and accepted/rejected
    results_df["p_value_fdr_adjusted"] = p_adjusted
    results_df["significant_at_05_fdr"] = rejected

    # returns updated dataframe with significance testing column
    return results_df

# conducts significance testing on permutation importance results
permutation_importance_results = add_significance_test(permutation_importance_results)

# adds another key "importance percenage of baseline" to each row
permutation_importance_results["importance_pct_of_baseline"] = (
    permutation_importance_results["rps_importance_mean"]
    / permutation_importance_results["baseline_rps"] * 100
)



# deriving the significance floor empirically (mean + 1 SD of the 10 noise-control features)

# selects rows that start with 'random_noise_feature'
noise_rows = permutation_importance_results[
    permutation_importance_results["feature_group"].str.startswith("random_noise_feature_")
]

# safety net to identify if there is a mislablled noise feature in the feature set
if len(noise_rows) != N_NOISE_FEATURES:
    raise ValueError(
        f"expected {N_NOISE_FEATURES} noise control features in results, found "
        f"{len(noise_rows)} - make sure they were added to numeric_stat_columns BEFORE "
        f"the correlation clustering step."
    )

# toggle for setting noise floor. =1 is mean of noise + 1 standard error
NOISE_FLOOR_MARGIN_SD = 1

# pulls out importance percentage of baseline for all noise columns and calculates the standard deviation
noise_floor_std = noise_rows["importance_pct_of_baseline"].std(ddof=1)

# adds the mean importance percentage of baseline importance from the 10 noise columns and adds it to the
# n times the noise floor standard deviation, where n is defined above
PRACTICAL_EFFECT_FLOOR_PCT = (
    noise_rows["importance_pct_of_baseline"].mean() + NOISE_FLOOR_MARGIN_SD * noise_floor_std
)

# prints the noise floor information
print(f"\nEmpirically-derived practical effect-size floor "
      f"({N_NOISE_FEATURES} noise control features: "
      f"noise floor:{PRACTICAL_EFFECT_FLOOR_PCT:.4f}% of baseline RPS")

# adds a column to the results dataframe that identifies if feature groups are practically important
permutation_importance_results["practically_important"] = (
    permutation_importance_results["significant_at_05_fdr"]
    & (permutation_importance_results["importance_pct_of_baseline"] > PRACTICAL_EFFECT_FLOOR_PCT)
)

# saves results to csv
permutation_importance_results.to_csv("logreg_classifier_permutation_importance.csv", index=False)

# ------------------------------------------------------------------------------------------------------

# backwards elimination - grouped RFECV

from sklearn.model_selection import TimeSeriesSplit

RFECV_RANDOM_STATE = 42
RFECV_N_SPLITS = 5


def build_logreg_classifier():
    # Fresh, unfitted classifier with the same hyperparameters as classifier_pipeline's model step
    return LogisticRegression(
        C=0.056605,
        l1_ratio=0.765096,
        solver="saga",
        tol=1e-3,
        max_iter=10000,
        class_weight="balanced",
        random_state=RFECV_RANDOM_STATE,
    )

# builds a fresh (unfitted) preprocessing+model pipeline containing only the raw columns
# belonging to the groups currently in play.
def build_pipeline_for_groups(current_groups):
    '''

    :param current_groups: list of current groups that have not yet been eliminated
    :return: returns a fresh, unfitted pipeline for this set of groups
    '''

    # contains current numeric columns
    current_numeric_cols = []

    # loops through current groups, flattening them into a single column list
    for group in current_groups:
        current_numeric_cols.extend(group)

    # defines column transformer: RobustScaler on whichever columns are still in play (not
    # "passthrough" - see note on the top-level preprocessing step above)
    current_preprocessing = ColumnTransformer(transformers=[
        ("numeric_stats", RobustScaler(), current_numeric_cols),
    ])

    # implements preprocessing and model pipeline
    current_pipeline = Pipeline(steps=[
        ("preprocessing", current_preprocessing),
        ("model", build_logreg_classifier()),
    ])

    # returns current pipeline
    return current_pipeline



# obtains associated importance for an input group
def get_group_importance(output_name_to_importance, group):
    '''
    :param output_name_to_importance: this is a dict containing importances of different column names
    :param group: a group that is still part of the model
    :return: summed importance across every column in this group
    '''

    # holds the group total
    total = 0.0

    # loops through all members of a group and finds the sum of the group's importance
    for col in group:

        # gets the appropriate key for the column held in 'col'
        key = f"numeric_stats__{col}"

        # sums the total importance for each group member
        total += output_name_to_importance.get(key, 0.0)

    return total


# generates cross-validation RPS score for current set of groups
def cv_score_for_groups(current_groups):
    '''
    :param current_groups: input list of lists of the current groups in the current model
    :return: array of integers that hold the RPS for each step of the cross validation for this set of groups
    '''
    # Runs TimeSeriesSplit CV, refitting a fresh pipeline per fold, and returns per-fold RPS
    # scores for the current group set.
    tscv = TimeSeriesSplit(n_splits=RFECV_N_SPLITS)

    # holds the rps values for each cross validation fold
    fold_rps = []

    # loops through time-series-split cross validation set.
    # train_idx is an array of row positions used for training
    # val_idx holds the row positions that are used for this fold's validation/testing

    for train_idx, val_idx in tscv.split(training_input):

        # creates training input for this fold
        fold_train_X = training_input.iloc[train_idx]

        # creates training answers for this fold
        fold_train_y = classifier_training_answers.iloc[train_idx]

        # creates testing input for this fold
        fold_val_X = training_input.iloc[val_idx]

        # creates testing answers for this fold
        fold_val_y = classifier_training_answers.iloc[val_idx]

        # builds a model pipeline for this current set of groups
        fold_pipeline = build_pipeline_for_groups(current_groups)

        # no manual sample_weight step needed here, unlike XGBoost - class_weight="balanced" is
        # already set natively on the LogisticRegression built inside build_pipeline_for_groups
        fold_pipeline.fit(fold_train_X, fold_train_y)

        # produces prob. distribution on this folds testing data
        fold_proba = fold_pipeline.predict_proba(fold_val_X)

        # generates an rps score for this fold and appends it to the list 'fold_rps'
        fold_rps.append(rps_score(fold_val_y.tolist(), fold_proba, classes_order=classes_order))

    # returns list of rps values
    return np.array(fold_rps)


# candidate groups for RFECV: Q1's permutation_groups, minus the 10 noise-control columns

# removes the noise features for candidacy for backwards elimination
rfecv_candidate_groups = [
    g for g in permutation_groups
    if not (len(g) == 1 and g[0].startswith("random_noise_feature_"))
]

# printing for cleanliness
print(f"\nStarting grouped RFECV with {len(rfecv_candidate_groups)} candidate groups "
      f"(noise-control groups excluded).")
print()

# converts current groups to a list
current_groups = list(rfecv_candidate_groups)

# holds list of eliminated groups from original set
rfecv_results = []

# step counter for backwards elimination
step = 0


# loops through all current groups to conduct RFECV backwards elimination

while len(current_groups) >= 1:

    # incrementing step counter
    step += 1

    # sources cross validation rps score for model based on current groups
    fold_rps = cv_score_for_groups(current_groups)

    # calculates mean rps score
    cv_mean = fold_rps.mean()

    # calculates standard deviation of cross validation rps values for current group of features. if
    # statement is safety net to avoid dividing by zero error
    cv_std = fold_rps.std(ddof=1) if len(fold_rps) > 1 else 0.0

    # calculates standard error of rps values for this current group based on the n-fold tss validation
    cv_se = cv_std / np.sqrt(RFECV_N_SPLITS)

    # printing to keep track of backwards elimination progress
    print(f"Step {step}: {len(current_groups)} group(s) remaining, CV RPS = {cv_mean:.4f} "
          f"(+/- SE {cv_se:.4f})")
    print()

    # stores results of backwards elimination in dict and appends to rfecv_results list
    rfecv_results.append({
        "step": step,
        "n_groups": len(current_groups),
        "cv_rps_mean": cv_mean,
        "cv_rps_std": cv_std,
        "cv_rps_se": cv_se,
        "groups_present": [", ".join(g) for g in current_groups],
    })

    # breaks loop if all groups have been looped through
    if len(current_groups) == 1:
        break  # nothing left to eliminate



    # builds fresh pipeline for current groups
    importance_pipeline = build_pipeline_for_groups(current_groups)

    # fits current model on training data. No manual sample_weight step needed - see note above
    importance_pipeline.fit(training_input, classifier_training_answers)


    # gets the feature names out from the preprocessing step and assigns them to output_names
    output_names = importance_pipeline.named_steps["preprocessing"].get_feature_names_out()

    # LogisticRegression has no feature_importances_ attribute (that's a tree-model-specific concept) -
    # it has coef_ instead, which for a multinomial model has shape (n_classes, n_features), i.e. one
    # full row of coefficients per class rather than a single importance value per feature. Since the
    # features were scaled by RobustScaler above, these coefficients are on a comparable footing with
    # each other (unlike raw, unscaled coefficients, which would not be), so summing the absolute
    # coefficient across the 3 classes gives a single, comparable importance value per feature - the
    # direct analogue of XGBoost's feature_importances_ used at this same step in that version of the
    # script.
    coef_matrix = importance_pipeline.named_steps["model"].coef_
    importances = np.abs(coef_matrix).sum(axis=0)

    # creates a dict that ties feature names to importances
    output_name_to_importance = dict(zip(output_names, importances))

    # collects group importances into a list
    group_importances = [
        get_group_importance(output_name_to_importance, group)
        for group in current_groups
    ]

    # obtains the lowest importance value index from the current group
    least_important_idx = int(np.argmin(group_importances))

    # removes the least important group
    eliminated_group = current_groups.pop(least_important_idx)
    print(f"   Eliminated: {', '.join(eliminated_group)} "
          f"(summed |coefficient| importance = {group_importances[least_important_idx]:.5f})")
    print()

# converts the list of dicts into a pandas dataframe
rfecv_results_df = pd.DataFrame(rfecv_results)

# saves results to a csv
rfecv_results_df.to_csv("logreg_classifier_rfecv_results.csv", index=False)


# selecting the best set of features

# selecting the index of the row with the lowest cv_rps mean from the pandas dataframe and storing in
# 'best_row'
best_row = rfecv_results_df.loc[rfecv_results_df["cv_rps_mean"].idxmin()]

# sourcing the best cv_rps score
best_score = best_row["cv_rps_mean"]

# sourcing the standard error of the best cv_rps score
best_se = best_row["cv_rps_se"]

# sourcing the best row within one standard error of the best

# selects the rows that have a mean cv_rps within one standard error of the lowest value in the whole dataset
within_one_se = rfecv_results_df[rfecv_results_df["cv_rps_mean"] <= best_score + best_se]

# returning the row with the lowest value in the column 'n_groups' from 'within_one_se'
one_se_row = within_one_se.loc[within_one_se["n_groups"].idxmin()]


# printing best result numbers
print(f"\nSimple best: {int(best_row['n_groups'])} group(s), CV RPS = {best_score:.4f}")
print(f"1-SE rule:   {int(one_se_row['n_groups'])} group(s), CV RPS = {one_se_row['cv_rps_mean']:.4f} "
      f"(overall 'best score' band: {best_score + best_se:.4f})")




# ploting CV RPS vs number of groups remaining


# creates figure (width, height)
fig, ax = plt.subplots(figsize=(10, 6))


# plots number of groups vs cv_rps
ax.errorbar(rfecv_results_df["n_groups"], rfecv_results_df["cv_rps_mean"],
            yerr=rfecv_results_df["cv_rps_se"], marker="o", markersize=3, linewidth=1)


# creates verticle line at 'simple best' number of groups
ax.axvline(x=best_row["n_groups"], color="green", linestyle="--",
           label=f"Best ({int(best_row['n_groups'])} groups)")

# creates vertical line at '1-SE best' number of groups
ax.axvline(x=one_se_row["n_groups"], color="orange", linestyle="--",
           label=f"1-SE ({int(one_se_row['n_groups'])} groups)")


# xlabel
ax.set_xlabel("Number of groups remaining")

# ylabel
ax.set_ylabel("CV RPS (TimeSeriesSplit, lower is better)")

# graph title
ax.set_title("Grouped RFECV: CV RPS vs. number of feature groups (Logistic Regression)")

# makes axis read left-to-right as elimination progresses (all groups -> 1 group)
ax.invert_xaxis()

# adds axis legend
ax.legend()

# cleanliness of graph
fig.tight_layout()

# saves figure to png
fig.savefig("logreg_classifier_rfecv_curve.png", dpi=200)

# closes figure
plt.close(fig)

# printing cleanliness
print("\nSaved elimination path to logreg_classifier_rfecv_results.csv and curve to "
      "logreg_classifier_rfecv_curve.png")