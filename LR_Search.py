
import numpy as np
import pandas as pd
import csv

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import loguniform, uniform

from sklearn.metrics import classification_report, make_scorer

#---------------------------------------------------------------------------------------------------------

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

# home_team and away_team are added here alongside the usual leakage/identifier columns, since this
# model excludes team identity entirely rather than encoding it
excluded_columns = [
    "home_score", "away_score", "full_time_result", "season", "match_id", "date",
    "is_matchweek1",
    "home_sentiment_vader", "away_sentiment_vader",
    "home_sentiment_llm", "away_sentiment_llm",
    "home_team", "away_team",
]

# adding the relevant feature column labels into a list. Since team names are already excluded above,
# every column in this list is numeric - there is no separate numeric_stat_columns/team_name_columns
# split needed for this model
feature_columns = []

for idx, col in enumerate(match_data.columns):
    if col not in excluded_columns:
        feature_columns.append(col)

# removing rows that contain ineligible data in the feature columns
initial_rows = len(match_data)
match_data = match_data.dropna(subset=feature_columns).reset_index(drop=True)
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

#-----------------------------------------------------------------------------------------------------

# preprocessing: scale every numeric feature column. No team-name transformer is needed since
# home_team/away_team were excluded above - StandardScaler is applied to all remaining columns
preprocessing = StandardScaler()

#------------------------------------------------------------------------------------------------------

# RPS calculation as a function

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


def rps_scorer_func(y_true, y_proba):
    return rps_score(y_true, y_proba, classes_order=['A', 'D', 'H'])

# turns the RPS function into something that can be called by RandomizedSearchCV
rps_scorer = make_scorer(
    rps_scorer_func,
    # a lower RPS is a better score, not a higher one
    greater_is_better=False,
    # call predict_proba(), not predict(), to get probabilities
    response_method="predict_proba"
)

#-----------------------------------------------------------------------------------------------------

# Logistic Regression hyperparameter search space
param_dist = {
    'model__C': loguniform(1e-3, 1e1),
    'model__l1_ratio': uniform(0, 1),
    'preprocessing': [StandardScaler(), RobustScaler()],
}

#-------------------------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------

# # # PART 1: model seed investigation - search seed fixed
#
# # defining time series split cross validation
# time_series_cv = TimeSeriesSplit(n_splits=5)
#
# # holds random state of fixed search seed
# FIXED_SEARCH_SEED = 42
#
# # holds random states of model seeds to test - these control randomness of the model i.e. saga's
# # stochastic sample shuffling during optimisation
# model_seeds_to_test = [42, 7, 123]
#
# # output list holding candidate configuration rows
# model_seed_results_rows = []
#
# # loops through model seeds
# for model_seed in model_seeds_to_test:
#
#     # Cleanliness printing
#     print(f"\n{'='*60}")
#     print(f"RUNNING SEARCH WITH MODEL random_state = {model_seed}")
#     print(f"(search seed fixed at {FIXED_SEARCH_SEED})")
#     print(f"{'='*60}")
#
#     # creates pipeline for implementing Logistic Regression Classification
#     classifier_pipeline = Pipeline(steps=[
#         ("preprocessing", preprocessing),
#         ("model", LogisticRegression(
#             random_state=model_seed,
#             solver="saga",
#
#             tol = 1e-3,
#             max_iter=10000,
#             class_weight="balanced",      # accounts for uneven numbers of H/D/A results
#
#         )),
#     ])
#
#     random_search = RandomizedSearchCV(
#         estimator=classifier_pipeline,
#         param_distributions=param_dist,
#         n_iter=100,
#         cv=time_series_cv,
#         scoring=rps_scorer,
#         verbose=1,
#         random_state=FIXED_SEARCH_SEED,   # constant search seed
#         n_jobs=-1
#     )
#
#     # fits the 100 configurations found by random search on the training data
#     random_search.fit(training_input, classifier_training_answers)
#
#     # Cleanliness printing
#     print(f"\nModel seed {model_seed} completed. Moving to next...\n")
#
#     # stores cross-validation results for all 100 candidates
#     cv_results = random_search.cv_results_
#
#     # obtains number of configurations carried out by RandomSearchCV
#     n_candidates = len(cv_results['mean_test_score'])
#
#     # creating a list of tuples containing the mean test score and the associated index (index,score).
#     # Note that this technically stores -RPS due to greater_is_better = False
#     candidate_scores = [(i, cv_results['mean_test_score'][i]) for i in range(n_candidates)]
#
#     # sorts the list of (index,score) pairs by the value of the second element, from highest to lowest
#     candidate_scores.sort(key=lambda x: x[1], reverse=True)
#
#     # creates a list of the original indicies of the (top 5) candidate scores from the cross-validation step.
#     top_5_indices = [idx for idx, score in candidate_scores[:5]]
#
#     # fits each of the top 5 configurations on the whole data
#     for rank, idx in enumerate(top_5_indices, start=1):
#
#         # obtains the parameter configuration for the associated index. This is a dict
#         params = cv_results['params'][idx]
#
#         # calculates RPS for this top 5 candidate
#         cv_rps_for_this_candidate = -cv_results['mean_test_score'][idx]
#
#         # creates model with candidate configurations
#
#         # clones pipeline
#         candidate_pipeline = clone(classifier_pipeline)
#
#         # sets parameter values for model using kwargs
#         candidate_pipeline.set_params(**params)
#
#         # fits model to training data
#         candidate_pipeline.fit(training_input, classifier_training_answers)
#
#         # confirms class order matches the hardcoded ['A', 'D', 'H'] assumption used in rps_scorer_func
#         # and below - LogisticRegression, like RandomForestClassifier, sorts string labels alphabetically
#         if rank == 1:
#             print("Logistic Regression classes_ order:", candidate_pipeline.named_steps["model"].classes_)
#
#         # stores class predictions of candidate model on test data inputs
#         candidate_test_predictions = candidate_pipeline.predict(test_input)
#
#         # stores candidate model probability distribution associated with each class, on test data inputs
#         candidate_test_proba = candidate_pipeline.predict_proba(test_input)
#
#         # stores candidate model probability distribution associated with each class, on training data inputs
#         # this is needed to calc training RPS
#         candidate_train_proba = candidate_pipeline.predict_proba(training_input)
#
#
#         # generates candidate train RPS score
#         candidate_train_rps = rps_score(
#             classifier_training_answers.tolist(),
#             candidate_train_proba, classes_order=['A', 'D', 'H']
#         )
#         # generates candidate test RPS score
#         candidate_test_rps = rps_score(
#             classifier_test_answers.tolist(),
#             candidate_test_proba, classes_order=['A', 'D', 'H']
#         )
#
#         # generates candidate classification report
#         report_dict = classification_report(
#             classifier_test_answers, candidate_test_predictions, output_dict=True
#         )
#
#         # creates a dictionary of all calculated variables
#         row = {
#             'model_random_state': model_seed,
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
#
#         # params is a dictionary that contains the candidate hyperparameter values. This adds it to the
#         # dict 'row'
#         row.update(params)
#
#         # The dictionary 'row' which will become a row in the final CSV, is then added to the list holding
#         # all the rows associated with a given seed.
#         model_seed_results_rows.append(row)
#
#
#         # Printing Cleanliness
#         print(f"\n--- Model seed {model_seed}, Rank {rank} (CV RPS: {cv_rps_for_this_candidate:.4f}) ---")
#         print(f"Params: {params}")
#         print(f"Train RPS: {candidate_train_rps:.4f}, Test RPS: {candidate_test_rps:.4f}")
#         print(classification_report(classifier_test_answers, candidate_test_predictions))
#
# #---------------------------------------------------------------------------------------------------------
# # writing model-seed results to CSV
#
# csv_filename = "top5_logreg_classifier_results_model_seed_check.csv"
#
# # column names in csv
# fixed_fieldnames = [
#     'model_random_state', 'rank', 'cv_rps', 'train_rps', 'test_rps', 'accuracy',
#     'A_precision', 'A_recall', 'A_f1',
#     'D_precision', 'D_recall', 'D_f1',
#     'H_precision', 'H_recall', 'H_f1',
# ]
#
# # creates list of hyperparameter names to add to csv column name list
# hyperparameter_fieldnames = [
#     k for k in model_seed_results_rows[0].keys() if k not in fixed_fieldnames
# ]
#
# # creates overall column name list
# fieldnames = fixed_fieldnames + hyperparameter_fieldnames
#
#
# # writes results to csv
# with open(csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
#     writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
#     writer.writeheader()
#     for row in model_seed_results_rows:
#         writer.writerow(row)
#
# print(f"\nAll model-seed results written to {csv_filename}")

#-------------------------------------------------------------------------------------------------------
# #-------------------------------------------------------------------------------------------------------
#
# # PART 2: search seed investigation - model seed fixed

# holds random state of fixed model seed
FIXED_MODEL_SEED = 42

time_series_cv = TimeSeriesSplit(n_splits=5)
# holds random states of search seeds to test - these control which of the 100 candidate parameter
# combinations RandomizedSearchCV happens to sample
search_seeds_to_test = [42, 7, 123]

# output list holding candidate configuration rows
search_seed_results_rows = []

# loops through search seeds
for search_seed in search_seeds_to_test:

    # Cleanliness printing
    print(f"\n{'='*60}")
    print(f"RUNNING SEARCH WITH SEARCH random_state = {search_seed}")
    print(f"(model seed fixed at {FIXED_MODEL_SEED})")
    print(f"{'='*60}")

    # creates pipeline for implementing Logistic Regression Classification
    classifier_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", LogisticRegression(
            random_state=FIXED_MODEL_SEED,
            solver="saga",
            tol=1e-3,
            max_iter=10000,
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
        random_state=search_seed,   # variable being looped
        n_jobs=-1
    )

    # fits the 100 configurations found by random search on the training data
    random_search.fit(training_input, classifier_training_answers)

    # Cleanliness printing
    print(f"\nSearch seed {search_seed} completed. Moving to next...\n")

    # stores cross-validation results for all 100 candidates
    cv_results = random_search.cv_results_

    # obtains number of configurations carried out by RandomSearchCV
    n_candidates = len(cv_results['mean_test_score'])

    # creating a list of tuples containing the mean test score and the associated index (index,score).
    # Note that this technically stores -RPS due to greater_is_better = False
    candidate_scores = [(i, cv_results['mean_test_score'][i]) for i in range(n_candidates)]

    # sorts the list of (index,score) pairs by the value of the second element, from highest to lowest
    candidate_scores.sort(key=lambda x: x[1], reverse=True)

    # creates a list of the original indicies of the (top 5) candidate scores from the cross-validation step.
    top_5_indices = [idx for idx, score in candidate_scores[:5]]

    # fits each of the top 5 configurations on the whole data
    for rank, idx in enumerate(top_5_indices, start=1):

        # obtains the parameter configuration for the associated index. This is a dict
        params = cv_results['params'][idx]

        # calculates RPS for this top 5 candidate
        cv_rps_for_this_candidate = -cv_results['mean_test_score'][idx]

        # creates model with candidate configurations

        # clones pipeline
        candidate_pipeline = clone(classifier_pipeline)

        # sets parameter values for model using kwargs
        candidate_pipeline.set_params(**params)

        # fits model to training data
        candidate_pipeline.fit(training_input, classifier_training_answers)

        # stores class predictions of candidate model on test data inputs
        candidate_test_predictions = candidate_pipeline.predict(test_input)

        # stores candidate model probability distribution associated with each class, on test data inputs
        candidate_test_proba = candidate_pipeline.predict_proba(test_input)

        # stores candidate model probability distribution associated with each class, on training data inputs
        # this is needed to calc training RPS
        candidate_train_proba = candidate_pipeline.predict_proba(training_input)


        # generates candidate train RPS score
        candidate_train_rps = rps_score(
            classifier_training_answers.tolist(),
            candidate_train_proba, classes_order=['A', 'D', 'H']
        )
        # generates candidate test RPS score
        candidate_test_rps = rps_score(
            classifier_test_answers.tolist(),
            candidate_test_proba, classes_order=['A', 'D', 'H']
        )

        # generates candidate classification report
        report_dict = classification_report(
            classifier_test_answers, candidate_test_predictions, output_dict=True
        )

        # creates a dictionary of all calculated variables
        row = {
            'search_random_state': search_seed,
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

        # params is a dictionary that contains the candidate hyperparameter values. This adds it to the
        # dict 'row'
        row.update(params)

        # The dictionary 'row' which will become a row in the final CSV, is then added to the list holding
        # all the rows associated with a given seed.
        search_seed_results_rows.append(row)


        # Printing Cleanliness
        print(f"\n--- Search seed {search_seed}, Rank {rank} (CV RPS: {cv_rps_for_this_candidate:.4f}) ---")
        print(f"Params: {params}")
        print(f"Train RPS: {candidate_train_rps:.4f}, Test RPS: {candidate_test_rps:.4f}")
        print(classification_report(classifier_test_answers, candidate_test_predictions))

#---------------------------------------------------------------------------------------------------------
# writing search-seed results to CSV

csv_filename = "top5_logreg_classifier_results_search_seed_check.csv"

# column names in csv
fixed_fieldnames = [
    'search_random_state', 'rank', 'cv_rps', 'train_rps', 'test_rps', 'accuracy',
    'A_precision', 'A_recall', 'A_f1',
    'D_precision', 'D_recall', 'D_f1',
    'H_precision', 'H_recall', 'H_f1',
]

# creates list of hyperparameter names to add to csv column name list
hyperparameter_fieldnames = [
    k for k in search_seed_results_rows[0].keys() if k not in fixed_fieldnames
]

# creates overall column name list
fieldnames = fixed_fieldnames + hyperparameter_fieldnames


# writes results to csv
with open(csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    for row in search_seed_results_rows:
        writer.writerow(row)

print(f"\nAll search-seed results written to {csv_filename}")