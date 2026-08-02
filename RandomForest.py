# Model Seed Investigation

import numpy as np
import pandas as pd
import csv

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import randint

from sklearn.metrics import classification_report, make_scorer

#---------------------------------------------------------------------------------------------------------
#
# path and name of the dataset to be used to comprise the training and testing data
dataset = "Fotmob_Dataset/model_input.csv"



match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])
match_data["date"] = pd.to_datetime(match_data["date"], format="%d/%m/%Y")
match_data = match_data.sort_values("date").reset_index(drop=True)

classifier_output_column = "full_time_result"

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

rows_before_cleaning = len(match_data)
match_data = match_data.dropna(subset=numeric_stat_columns).reset_index(drop=True)
rows_removed = rows_before_cleaning - len(match_data)

print(f"Removed {rows_removed} matches with incomplete rolling-average history "
      f"(each team's first match in the dataset, before any prior-form data "
      f"exists). {len(match_data)} matches remain.")

feature_data = match_data[feature_columns].copy()
match_results = match_data[classifier_output_column].copy()

separation_point = int(len(match_data) * 0.8)

training_input = feature_data[:separation_point]
test_input = feature_data[separation_point:]

classifier_training_answers = match_results[:separation_point]
classifier_test_answers = match_results[separation_point:]

#---------------------------------------------------------------------------------------------------------

preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", "passthrough", numeric_stat_columns),
    ("team_names", OneHotEncoder(handle_unknown="ignore"), team_name_columns),
])

#-------------------------------------------------------------------------------------------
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


def rps_scorer_func(y_true, y_proba):
    return rps_score(y_true, y_proba, classes_order=['A', 'D', 'H'])

rps_scorer = make_scorer(
    rps_scorer_func,
    greater_is_better=False,
    response_method="predict_proba"
)

#------------------------------------------------------------------------------------------------------

param_dist = {
    'model__n_estimators': randint(100, 600),
    'model__max_depth': [3, 5, 7],
    'model__min_samples_split': randint(2, 20),
    'model__min_samples_leaf': randint(5, 15),
    'model__max_features': ['sqrt', 'log2', 0.5, None],
    'model__min_impurity_decrease': [0.0, 0.0005, 0.001, 0.005],
    'model__bootstrap': [True],
    'model__criterion': ["gini", "entropy"],
    'model__max_samples': [0.5, 0.7, 0.9, None],
}

time_series_cv = TimeSeriesSplit(n_splits=5)

# ------------------------------------------------------------------
# Model-internal random_state robustness check
# ------------------------------------------------------------------
# Search seed is now held FIXED - only the model's own internal
# random_state (bootstrap sampling, feature subsampling per split)
# varies across runs. This isolates whether that source of
# randomness meaningfully changes results, separate from which
# candidates the search happens to explore.

FIXED_SEARCH_SEED = 42

model_seeds_to_test = [42, 7, 123]  # add/remove model-internal seeds here

all_seeds_results_rows = []

for model_seed in model_seeds_to_test:

    print(f"\n{'='*60}")
    print(f"RUNNING SEARCH WITH MODEL random_state = {model_seed}")
    print(f"(search seed fixed at {FIXED_SEARCH_SEED})")
    print(f"{'='*60}")

    classifier_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", RandomForestClassifier(
            random_state=model_seed,   # <-- this is what's varying now
            n_jobs=-1,
            class_weight="balanced",
        )),
    ])

    random_search = RandomizedSearchCV(
        estimator=classifier_pipeline,
        param_distributions=param_dist,
        n_iter=100,
        cv=time_series_cv,
        scoring=rps_scorer,
        verbose=1,
        random_state=FIXED_SEARCH_SEED,   # <-- this stays constant
        n_jobs=-1
    )

    random_search.fit(training_input, classifier_training_answers)

    print(f"\nModel seed {model_seed} completed. Moving to next...\n")

    cv_results = random_search.cv_results_
    n_candidates = len(cv_results['mean_test_score'])

    candidate_scores = [(i, cv_results['mean_test_score'][i]) for i in range(n_candidates)]
    candidate_scores.sort(key=lambda x: x[1], reverse=True)

    top_5_indices = [idx for idx, score in candidate_scores[:5]]

    for rank, idx in enumerate(top_5_indices, start=1):
        params = cv_results['params'][idx]
        cv_rps_for_this_candidate = -cv_results['mean_test_score'][idx]

        candidate_pipeline = clone(classifier_pipeline)
        candidate_pipeline.set_params(**params)
        candidate_pipeline.fit(training_input, classifier_training_answers)

        candidate_test_predictions = candidate_pipeline.predict(test_input)
        candidate_test_proba = candidate_pipeline.predict_proba(test_input)
        candidate_train_proba = candidate_pipeline.predict_proba(training_input)

        candidate_train_rps = rps_score(
            classifier_training_answers.tolist(), candidate_train_proba, classes_order=['A', 'D', 'H']
        )
        candidate_test_rps = rps_score(
            classifier_test_answers.tolist(), candidate_test_proba, classes_order=['A', 'D', 'H']
        )

        report_dict = classification_report(
            classifier_test_answers, candidate_test_predictions, output_dict=True
        )

        row = {
            'model_random_state': model_seed,
            'rank': rank,
            'cv_rps': cv_rps_for_this_candidate,
            'train_rps': candidate_train_rps,
            'test_rps': candidate_test_rps,
            'accuracy': report_dict['accuracy'],
            'A_precision': report_dict['A']['precision'],
            'A_recall': report_dict['A']['recall'],
            'A_f1': report_dict['A']['f1-score'],
            'D_precision': report_dict['D']['precision'],
            'D_recall': report_dict['D']['recall'],
            'D_f1': report_dict['D']['f1-score'],
            'H_precision': report_dict['H']['precision'],
            'H_recall': report_dict['H']['recall'],
            'H_f1': report_dict['H']['f1-score'],
        }
        row.update(params)

        all_seeds_results_rows.append(row)

        print(f"\n--- Model seed {model_seed}, Rank {rank} (CV RPS: {cv_rps_for_this_candidate:.4f}) ---")
        print(f"Params: {params}")
        print(f"Train RPS: {candidate_train_rps:.4f}, Test RPS: {candidate_test_rps:.4f}")
        print(classification_report(classifier_test_answers, candidate_test_predictions))

# ------------------------------------------------------------------
# Write ALL model seeds' results to a single CSV
# ------------------------------------------------------------------

csv_filename = "top5_rf_classifier_results_model_seed_check.csv"

fixed_fieldnames = [
    'model_random_state', 'rank', 'cv_rps', 'train_rps', 'test_rps', 'accuracy',
    'A_precision', 'A_recall', 'A_f1',
    'D_precision', 'D_recall', 'D_f1',
    'H_precision', 'H_recall', 'H_f1',
]
hyperparameter_fieldnames = [
    k for k in all_seeds_results_rows[0].keys() if k not in fixed_fieldnames
]
fieldnames = fixed_fieldnames + hyperparameter_fieldnames

with open(csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    for row in all_seeds_results_rows:
        writer.writerow(row)

print(f"\nAll model-seed results written to {csv_filename}")





#------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------

# CV search Seed Investigation

# import random
#
# # load in the relevant packages
#
# import numpy as np
# import pandas as pd
# import matplotlib as plt
#
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import OneHotEncoder
# from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
#
# from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
# from scipy.stats import randint
#
# from sklearn.metrics import (
#     accuracy_score, classification_report, confusion_matrix,
#     mean_absolute_error, mean_squared_error, r2_score, make_scorer)
#
# #---------------------------------------------------------------------------------------------------------
#
#
# # data processing: load in csv, make sure it can be read, Sort fixtures so that they are in chronological
# # order, break up csv into appropriate columns that can be fed into the pipeline/model.
#
# dataset = "Fotmob_Dataset/model_input.csv"
#
# # load csv. The date column is assumed to be sorted in chronological order already
# match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])
#
# # Ensure date column is datetime data type for appropriate chronological sorting
# match_data["date"] = pd.to_datetime(match_data["date"], format="%d/%m/%Y")
#
# # Sort matches by chronological order. Makes sure index is in line with this chronological ordering.
# # drop=True ensures that the data takes on the new indicies associated with chronological ordering rather
# # than their original indicies
# match_data = match_data.sort_values("date").reset_index(drop=True)
#
# # Create the two prediction targets. Result classifier and Goal difference calculation
#
# classifier_output_column = "full_time_result"      # values: "H", "D", or "A"
#
# copy = match_data.copy()
#
# # adding a goal difference column for the regression model
# match_data["goal_difference"] = (
#     copy["home_score"] - copy["away_score"]
# )
# regressor_output_column = "goal_difference"
#
# #  Decide which columns are features vs which must be excluded
# excluded_columns = ["home_score", "away_score", "full_time_result","season", "match_id", "date",
#                     "goal_difference"]
#
# # create variable for the feature columns
#
# feature_columns = []
#
# # if colum name isnt on exclusion list, add it to the list of feature columns
# for feature in match_data.columns:
#     if feature not in excluded_columns:
#         feature_columns.append(feature)
#
#
# team_name_columns = ["home_team", "away_team"]
#
# # selecting numeric columns from the feature column set
# numeric_stat_columns = []
#
# for numeric_col in feature_columns:
#     if numeric_col not in team_name_columns:
#         numeric_stat_columns.append(numeric_col)
#
#
# # Remove matches with incomplete rolling-average history. Every time a new team enters the premier league,
# # for a new season, they will initially have incomplete rolling average data. This code addresses that issue.
#
# rows_before_cleaning = len(match_data)
#
# # drops any columns containing incomplete information in the numeric stat columns
#
# # there are approx 17 fixtures in the dataset that do not have complete numerical data. This is from clubs
# # being relegated/promoted meaning they occasionally lack continuous rolling average data.
# match_data = match_data.dropna(subset=numeric_stat_columns).reset_index(drop=True)
# rows_removed = rows_before_cleaning - len(match_data)
#
# print(f"Removed {rows_removed} matches with incomplete rolling-average history "
#       f"(each team's first match in the dataset, before any prior-form data "
#       f"exists). {len(match_data)} matches remain.")
#
# # Build the final input features and the two prediction targets (goal difference and match result)
# feature_data = match_data[feature_columns].copy()
# match_results = match_data[classifier_output_column].copy()
# goal_differences = match_data[regressor_output_column].copy()
#
#
# # split data into training and testing set. 80/20 split
# separation_point = int(len(match_data) * 0.8)
#
# training_input = feature_data[:separation_point]
# test_input = feature_data[separation_point:]
#
# classifier_training_answers = match_results[:separation_point]
# classifier_test_answers = match_results[separation_point:]
#
# regressor_training_answers = goal_differences[:separation_point]
# regressor_test_answers = goal_differences[separation_point:]
#
# #---------------------------------------------------------------------------------------------------------
# # next is to define the model/pipeline, including associated hyperparameters
#
# # Team names need to be converted into numbers before a Random Forest can use
# # them. OneHotEncoder turns each team into its own on/off (1/0) column. This allows for clearer
# # understanding of feature meaning with regard to feature importance calculations
#
#
# # transformers allows you to define transformations for different subsets of columns and stitch them
# # together side by side
# # The syntax is of the order: transformers = [(name, transformer, applied_column), ...]
#
# # passthrough simply leaves the columns unchanged. OneHotEncoder, emplies one-hot-encoding to
# # team_name_columns, creating a new column for each team that appears in the home team column, and for each
# # that appears in the away team column.
#
# # 'preprocessing' the variable is the actual feature dataset used in the model
# preprocessing = ColumnTransformer(transformers=[
#     ("numeric_stats", "passthrough", numeric_stat_columns),
#     ("team_names", OneHotEncoder(handle_unknown="ignore"), team_name_columns),
# ])
#
#
# #  creating the classifier pipeline. This chains together the preprocessing and the model creation
#
# classifier_pipeline = Pipeline(steps=[
#     ("preprocessing", preprocessing),
#     ("model", RandomForestClassifier(
#         n_estimators=500,      # number of decision trees in the forest
#         min_samples_leaf=2,    # avoids trees splitting down to single, noisy examples
#         random_state=42,       # makes results reproducible
#         n_jobs=-1,              # use all available CPU cores
#         class_weight="balanced",  # accounts for uneven numbers of H/D/A results
#     )),
# ])
#
# # creating the regressor model pipeline, utilising the previously defined preprocessing
#
# regressor_pipeline = Pipeline(steps=[
#     ("preprocessing", preprocessing),
#     ("model", RandomForestRegressor(
#         n_estimators=500,
#         min_samples_leaf=5,
#         random_state=42,
#         n_jobs=-1,
#
#     )),
# ])
#
# #-------------------------------------------------------------------------------------------
# # RPS calculation as a function
# from sklearn.metrics import make_scorer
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
#
# def rps_scorer_func(y_true, y_proba):
#     return rps_score(y_true, y_proba, classes_order=['A', 'D', 'H'])
#
# rps_scorer = make_scorer(
#     rps_scorer_func,
#     greater_is_better=False,  # lower RPS is better
#     response_method="predict_proba"# needs_proba=True
# )
# #------------------------------------------------------------------------------------------------------
# # next step is to define the relevant parameters for cross-validation
#
# param_dist = {
#     'model__n_estimators': randint(100, 600), # number of trees
#     'model__max_depth': [3, 5, 7], # max depth
#     'model__min_samples_split': randint(2, 20), # minimum samples at a node required to split it
#     'model__min_samples_leaf': randint(5, 15), # minimum samples required at a leaf
#     'model__max_features': ['sqrt', 'log2', 0.5, None],
#     'model__min_impurity_decrease': [0.0, 0.0005, 0.001, 0.005],
#     'model__bootstrap': [True],
#     'model__criterion': ["gini", "entropy"],
#     'model__max_samples': [0.5, 0.7, 0.9, None],
#
# }
#
# # Set up RandomizedSearchCV for classifier. This optimizes the parameters for the classifier model
#
# import csv
# from sklearn.base import clone
#
# # ------------------------------------------------------------------
# # Multi-seed setup
# # ------------------------------------------------------------------
#
# seeds_to_test = [42, 7, 123]  # add/remove seeds here as needed
#
# time_series_cv = TimeSeriesSplit(n_splits=5)
#
# # class balance check - only needs to run once, since fold structure
# # doesn't depend on the seed (it's based on data order, not randomness)
# for fold_number, (train_idx, val_idx) in enumerate(time_series_cv.split(training_input), start=1):
#     train_fold_labels = classifier_training_answers.iloc[train_idx]
#     val_fold_labels = classifier_training_answers.iloc[val_idx]
#
#     print(f"\n--- Fold {fold_number} ---")
#     print(f"Train size: {len(train_idx)}, Validation size: {len(val_idx)}")
#     print("Train label distribution:")
#     print(train_fold_labels.value_counts(normalize=True).round(3))
#     print("Validation label distribution:")
#     print(val_fold_labels.value_counts(normalize=True).round(3))
#
# # this will accumulate rows across ALL seeds before writing to CSV once at the end
# all_seeds_results_rows = []
#
# for seed in seeds_to_test:
#
#     print(f"\n{'='*60}")
#     print(f"RUNNING SEARCH FOR SEED = {seed}")
#     print(f"{'='*60}")
#
#     random_search = RandomizedSearchCV(
#         estimator=classifier_pipeline,
#         param_distributions=param_dist,
#         n_iter=100,
#         cv=time_series_cv,
#         scoring=rps_scorer,
#         verbose=1,          # reduced from 2 to keep multi-seed output more readable
#         random_state=seed,
#         n_jobs=-1
#     )
#
#     random_search.fit(training_input, classifier_training_answers)
#
#     # ------------------------------------------------------------------
#     # Extract top 5 candidates by CV RPS for THIS seed
#     # ------------------------------------------------------------------
#
#     cv_results = random_search.cv_results_
#     n_candidates = len(cv_results['mean_test_score'])
#
#     candidate_scores = [(i, cv_results['mean_test_score'][i]) for i in range(n_candidates)]
#     candidate_scores.sort(key=lambda x: x[1], reverse=True)
#
#     top_5_indices = [idx for idx, score in candidate_scores[:5]]
#
#     for rank, idx in enumerate(top_5_indices, start=1):
#         params = cv_results['params'][idx]
#         cv_rps_for_this_candidate = -cv_results['mean_test_score'][idx]
#
#         candidate_pipeline = clone(classifier_pipeline)
#         candidate_pipeline.set_params(**params)
#         candidate_pipeline.fit(training_input, classifier_training_answers)
#
#         candidate_test_predictions = candidate_pipeline.predict(test_input)
#         candidate_test_proba = candidate_pipeline.predict_proba(test_input)
#         candidate_train_proba = candidate_pipeline.predict_proba(training_input)
#
#         candidate_train_rps = rps_score(
#             classifier_training_answers.tolist(), candidate_train_proba, classes_order=['A', 'D', 'H']
#         )
#         candidate_test_rps = rps_score(
#             classifier_test_answers.tolist(), candidate_test_proba, classes_order=['A', 'D', 'H']
#         )
#
#         report_dict = classification_report(
#             classifier_test_answers, candidate_test_predictions, output_dict=True
#         )
#
#         row = {
#             'seed': seed,
#             'rank': rank,
#             'cv_rps': cv_rps_for_this_candidate,
#             'train_rps': candidate_train_rps,
#             'test_rps': candidate_test_rps,
#             'accuracy': report_dict['accuracy'],
#             'A_precision': report_dict['A']['precision'],
#             'A_recall': report_dict['A']['recall'],
#             'A_f1': report_dict['A']['f1-score'],
#             'D_precision': report_dict['D']['precision'],
#             'D_recall': report_dict['D']['recall'],
#             'D_f1': report_dict['D']['f1-score'],
#             'H_precision': report_dict['H']['precision'],
#             'H_recall': report_dict['H']['recall'],
#             'H_f1': report_dict['H']['f1-score'],
#         }
#         row.update(params)
#
#         all_seeds_results_rows.append(row)
#
#         print(f"\n--- Seed {seed}, Rank {rank} (CV RPS: {cv_rps_for_this_candidate:.4f}) ---")
#         print(f"Params: {params}")
#         print(f"Train RPS: {candidate_train_rps:.4f}, Test RPS: {candidate_test_rps:.4f}")
#         print(classification_report(classifier_test_answers, candidate_test_predictions))
#
# # ------------------------------------------------------------------
# # Write ALL seeds' results to a single CSV
# # ------------------------------------------------------------------
#
# csv_filename = "top5_rf_classifier_results_multiseed.csv"
#
# fixed_fieldnames = [
#     'seed', 'rank', 'cv_rps', 'train_rps', 'test_rps', 'accuracy',
#     'A_precision', 'A_recall', 'A_f1',
#     'D_precision', 'D_recall', 'D_f1',
#     'H_precision', 'H_recall', 'H_f1',
# ]
# hyperparameter_fieldnames = list(all_seeds_results_rows[0].keys() - set(fixed_fieldnames))
# # preserve a consistent, readable order for hyperparameter columns
# hyperparameter_fieldnames = [
#     k for k in all_seeds_results_rows[0].keys() if k not in fixed_fieldnames
# ]
# fieldnames = fixed_fieldnames + hyperparameter_fieldnames
#
# with open(csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
#     writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
#     writer.writeheader()
#     for row in all_seeds_results_rows:
#         writer.writerow(row)
#
# print(f"\nAll seeds' top 5 results written to {csv_filename}")
#
# #---------------------------------------------------------------------
# # use the best estimator found by the search for predictions
# classifier_predicted_result = random_search.predict(test_input)
# prob_dist = random_search.predict_proba(test_input)
#
# #----------------------------------------------------------------------------
# # next is to actually train the model on the allocated training data
#
#
#
#
# # # classifier training
# # classifier_pipeline.fit(training_input, classifier_training_answers)
# #
# # # generates predictions on test data
# # classifier_predicted_result = classifier_pipeline.predict(test_input)
# #
# # # regressor training
# # regressor_pipeline.fit(training_input, regressor_training_answers)
# #
# # # using the model to make predictions. This is an array of predicted goal differences for the last 20% of data
# # predicted_goal_difference = regressor_pipeline.predict(test_input)
#
# # # Turn a predicted goal difference into a match result
# #
# def goal_difference_to_result(predicted_difference):
#     if predicted_difference > 0.5:
#         return "H"
#     elif predicted_difference < -0.5:
#         return "A"
#     return "D"
#
# # holds implied result of goal difference prediction
# regressor_predicted_result = []
#
# # for value in predicted_goal_difference:
# #     regressor_predicted_result.append(goal_difference_to_result(value))
# #-----------------------------------------------------------------------------------------------------------
# # # next is to calculate the relevant evaluation metrics i.e. RPS, mean RPS, R^2, etc, etc
# #
# # # RPS calculation - Classifier
# #
# # print(classifier_pipeline.classes_)# determines order
#
# # # creates variable for prob dist of data in test set
# # prob_dist = classifier_pipeline.predict_proba(test_input)
#
#
# # # actual match results for test data. .tolist() removes the indexing associated with csv columns
# # classifier_test_answers = classifier_test_answers.tolist()
# #
# # # creates one hot encoding list for the purpose of RPS calculation
# # encode_list = []
# #
# # for j in classifier_test_answers:
# #     match j:
# #         case 'A':
# #             encode_list.append([1, 0, 0])
# #         case 'D':
# #             encode_list.append([0, 1, 0])
# #
# #         case 'H':
# #             encode_list.append([0, 0, 1])
# #
# #
# # k  = 3
# # RPS_list = []
# #
# # # iterating through entire set of fixtures in test data set
# # for m in range(len(prob_dist)):
# #     cum_pred = 0
# #     cum_actual = 0
# #     total = 0
# #
# #     # iterating through the actual distribution for each feature and associated one hot encoding
# #     for n in range(k):
# #         cum_pred += prob_dist[m][n]
# #         cum_actual += encode_list[m][n]
# #         total += (cum_pred - cum_actual) ** 2
# #
# #     RPS = float(total/(k-1))
# #     RPS_list.append(RPS)
# #     total  = 0
# #
# # overall_mean_RPS = sum(RPS_list)/len(RPS_list)
# # print(f"Mean RPS across test set of {len(RPS_list)} matches is: {overall_mean_RPS:.4f}")
# #
# #
# # # calculating RPS by class i.e. RPS for all H games, D, games, A games, etc....
# #
# # RPS_by_class = {"H": [], "D":[], "A": []}
# #
# # # adding each rps score to the relevant section of the dictionary depending on the result it belongs to
# # for actual, rps in zip(classifier_test_answers, RPS_list):
# #     RPS_by_class[actual].append(rps)
# #
# # # outputting the mean score associated with each match outcome in the test data
# # for match_outcome, rps_scores in RPS_by_class.items():
# #     mean_rps = np.mean(rps_scores)
# #     print(f"Mean RPS when actual result = {match_outcome}: {mean_rps:.4f} "
# #           f"({len(rps_scores)} matches)")
#
#
#
#
# # # classification report for classifier model
# #
# # classifier_report = classification_report(classifier_test_answers, classifier_predicted_result)
# # print("Classifier Report:",classifier_report, sep="\n")
#
# # # classification report for regressor model using goal differential implied outcomes as the predictions
# # # note that this uses classifier_test answers since the test answers should be the same for both in this case
# #
# # regressor_report = classification_report(classifier_test_answers, regressor_predicted_result)
# # print("Regressor Report:",regressor_report, sep="\n")
#
#
# # # calculating regression evaluation metrics
# # mean_absolute_error_value = mean_absolute_error(regressor_test_answers, predicted_goal_difference)
# # root_mean_squared_error_value = mean_squared_error(regressor_test_answers, predicted_goal_difference) ** 0.5
# # r_squared_value = r2_score(regressor_test_answers, predicted_goal_difference)
# #
# # print(f"Mean Absolute Error:      {mean_absolute_error_value:.3f}")
# # print(f"Root Mean Squared Error:  {root_mean_squared_error_value:.3f}")
# # print(f"R-squared:                {r_squared_value:.3f}")
#
#
# # NEED TO ADD FEATURE IMPORTANCE MEASURES - UTILIZE PERMUTATION IMPORTANCE
#
#
#
# # best parameters for classification model
# print("Best params:", random_search.best_params_)
#
# # classification report for best parameter configration for classifier
# classifier_report = classification_report(classifier_test_answers, classifier_predicted_result)
# print("Classifier Report:",classifier_report, sep="\n")
#
# # # overfitting check - note that it still says accuracy
# # train_predictions = random_search.predict(training_input)
# # train_accuracy = accuracy_score(classifier_training_answers, train_predictions)
# # test_accuracy = accuracy_score(classifier_test_answers, classifier_predicted_result)
#
# # RPS Overfitting check
# train_prob_dist = random_search.predict_proba(training_input)
# train_rps = rps_score(classifier_training_answers.tolist(), train_prob_dist, classes_order=['A','D','H'])
# test_rps = rps_score(classifier_test_answers.tolist() if not isinstance(classifier_test_answers, list) else classifier_test_answers, prob_dist, classes_order=['A','D','H'])
#
#
# # cv score calculation - useful for part of the overfitting check
# best_index = random_search.best_index_
# cv_score_for_best_params = -random_search.cv_results_['mean_test_score'][best_index]
#
# # gives you the mean RPS score for all candidate configurations from the random search
# print(random_search.cv_results_['mean_test_score'])
# #print(f"CV score (mean across folds) for best params: {cv_score_for_best_params}")
#
#
#
# # print(f"Train accuracy: {train_accuracy:.4f}")
# # print(f"Test accuracy:  {test_accuracy:.4f}")
#
# print(f"Train RPS: {train_rps:.4f}")
# print(f"Test RPS:  {test_rps:.4f}")
# print(f"CV RPS:    {cv_score_for_best_params:.4f}")
#
# print("Model classes_ order:", random_search.best_estimator_.named_steps['model'].classes_)
#
# # final part is to plot graphs of these associated findings-------~~~~~~~~~~~~~~~~~~~~~~~~