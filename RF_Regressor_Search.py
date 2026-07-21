# load in the relevant packages

import numpy as np
import pandas as pd
import csv

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import randint

from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score,
                             precision_recall_fscore_support)

#---------------------------------------------------------------------------------------------------------
# data processing

dataset = "Fotmob_Dataset/model_input.csv"

match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])
match_data["date"] = pd.to_datetime(match_data["date"], format="%d/%m/%Y")
match_data = match_data.sort_values("date").reset_index(drop=True)

match_data["goal_difference"] = match_data["home_score"] - match_data["away_score"]
regressor_output_column = "goal_difference"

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

rows_before_cleaning = len(match_data)
match_data = match_data.dropna(subset=numeric_stat_columns).reset_index(drop=True)
rows_removed = rows_before_cleaning - len(match_data)

print(f"Removed {rows_removed} matches with incomplete rolling-average history "
      f"(each team's first match in the dataset, before any prior-form data "
      f"exists). {len(match_data)} matches remain.")

feature_data = match_data[feature_columns].copy()
goal_differences = match_data[regressor_output_column].copy()
actual_results = match_data["full_time_result"].copy()


separation_point = int(len(match_data) * 0.8)

training_input = feature_data[:separation_point]
test_input = feature_data[separation_point:]

regressor_training_answers = goal_differences[:separation_point]
regressor_test_answers = goal_differences[separation_point:]

training_actual_results = actual_results[:separation_point]
test_actual_results = actual_results[separation_point:]

#---------------------------------------------------------------------------------------------------------
# preprocessing

preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", "passthrough", numeric_stat_columns),
    ("team_names", OneHotEncoder(handle_unknown="ignore"), team_name_columns),
])

def goal_difference_to_result(predicted_difference):
    if predicted_difference > 0.5:
        return "H"
    elif predicted_difference < -0.5:
        return "A"
    return "D"

RESULT_CLASSES = ["A", "D", "H"]  # alphabetical, matches classifier's classes_order convention

def classification_metrics_from_predictions(true_labels, predicted_differences):
    """Converts predicted goal differences to H/D/A via the threshold rule, then computes
    accuracy plus per-class precision/recall/F1 in the same column layout as the classifier CSVs."""
    predicted_labels = [goal_difference_to_result(pred) for pred in predicted_differences]

    accuracy = accuracy_score(true_labels, predicted_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=RESULT_CLASSES, zero_division=0
    )

    metrics = {"accuracy": accuracy}
    for idx, cls in enumerate(RESULT_CLASSES):
        metrics[f"{cls}_precision"] = precision[idx]
        metrics[f"{cls}_recall"] = recall[idx]
        metrics[f"{cls}_f1"] = f1[idx]

    return metrics

#------------------------------------------------------------------------------------------------------
# shared parameter search space for both checks

param_dist = {
    'model__n_estimators': randint(100, 600),
    'model__max_depth': [3, 5, 7],
    'model__min_samples_split': randint(2, 20),
    'model__min_samples_leaf': randint(5, 15),
    'model__max_features': ['sqrt', 'log2', 0.5, None],
    'model__min_impurity_decrease': [0.0, 0.0005, 0.001, 0.005],
    'model__bootstrap': [True],
    'model__criterion': ["squared_error", "absolute_error"],
    'model__max_samples': [0.5, 0.7, 0.9, None],
}

time_series_cv = TimeSeriesSplit(n_splits=5)

#===========================================================================================
# PART 1: Model-internal random_state robustness check (runs first)
#===========================================================================================
# Search seed held FIXED - only the model's own internal random_state
# (bootstrap sampling, feature subsampling per split) varies.

FIXED_SEARCH_SEED = 42

model_seeds_to_test = [42, 7, 123]

model_seed_results_rows = []

for model_seed in model_seeds_to_test:

    print(f"\n{'='*60}")
    print(f"MODEL SEED CHECK: model random_state = {model_seed}")
    print(f"(search seed fixed at {FIXED_SEARCH_SEED})")
    print(f"{'='*60}")

    regressor_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", RandomForestRegressor(
            random_state=model_seed,
            n_jobs=1,
        )),
    ])

    random_search = RandomizedSearchCV(
        estimator=regressor_pipeline,
        param_distributions=param_dist,
        n_iter=100,
        cv=time_series_cv,
        scoring='neg_mean_squared_error',
        verbose=1,
        random_state=FIXED_SEARCH_SEED,
        n_jobs=-1
    )

    random_search.fit(training_input, regressor_training_answers)

    print(f"\nModel seed {model_seed} completed. Moving to next...\n")

    cv_results = random_search.cv_results_
    n_candidates = len(cv_results['mean_test_score'])

    candidate_scores = [(i, cv_results['mean_test_score'][i]) for i in range(n_candidates)]
    candidate_scores.sort(key=lambda x: x[1], reverse=True)

    top_5_indices = [idx for idx, score in candidate_scores[:5]]

    for rank, idx in enumerate(top_5_indices, start=1):
        params = cv_results['params'][idx]
        cv_mse_for_this_candidate = -cv_results['mean_test_score'][idx]

        candidate_pipeline = clone(regressor_pipeline)
        candidate_pipeline.set_params(**params)
        candidate_pipeline.fit(training_input, regressor_training_answers)

        candidate_train_predictions = candidate_pipeline.predict(training_input)
        candidate_test_predictions = candidate_pipeline.predict(test_input)

        candidate_train_mse = mean_squared_error(regressor_training_answers, candidate_train_predictions)
        candidate_train_rmse = candidate_train_mse ** 0.5
        candidate_train_mae = mean_absolute_error(regressor_training_answers, candidate_train_predictions)
        candidate_train_r2 = r2_score(regressor_training_answers, candidate_train_predictions)

        candidate_test_mse = mean_squared_error(regressor_test_answers, candidate_test_predictions)
        candidate_test_rmse = candidate_test_mse ** 0.5
        candidate_test_mae = mean_absolute_error(regressor_test_answers, candidate_test_predictions)
        candidate_test_r2 = r2_score(regressor_test_answers, candidate_test_predictions)

        classification_metrics = classification_metrics_from_predictions(
            test_actual_results, candidate_test_predictions
        )

        row = {
            'model_random_state': model_seed,
            'rank': rank,
            'cv_mse': cv_mse_for_this_candidate,
            'train_mse': candidate_train_mse,
            'train_rmse': candidate_train_rmse,
            'train_mae': candidate_train_mae,
            'train_r2': candidate_train_r2,
            'test_mse': candidate_test_mse,
            'test_rmse': candidate_test_rmse,
            'test_mae': candidate_test_mae,
            'test_r2': candidate_test_r2,
        }
        row.update(classification_metrics)
        row.update(params)

        model_seed_results_rows.append(row)

        print(f"\n--- Model seed {model_seed}, Rank {rank} (CV MSE: {cv_mse_for_this_candidate:.4f}) ---")
        print(f"Params: {params}")
        print(f"Train MAE: {candidate_train_mae:.4f}, Train RMSE: {candidate_train_rmse:.4f}, Train R2: {candidate_train_r2:.4f}")
        print(f"Test MAE:  {candidate_test_mae:.4f}, Test RMSE:  {candidate_test_rmse:.4f}, Test R2:  {candidate_test_r2:.4f}")

model_seed_csv_filename = "top5_rf_regressor_results_model_seed_check.csv"

fixed_fieldnames_model = [
    'model_random_state', 'rank', 'cv_mse',
    'train_mse', 'train_rmse', 'train_mae', 'train_r2',
    'test_mse', 'test_rmse', 'test_mae', 'test_r2',
    'accuracy',
    'A_precision', 'A_recall', 'A_f1',
    'D_precision', 'D_recall', 'D_f1',
    'H_precision', 'H_recall', 'H_f1',
]
hyperparameter_fieldnames_model = [
    k for k in model_seed_results_rows[0].keys() if k not in fixed_fieldnames_model
]
fieldnames_model = fixed_fieldnames_model + hyperparameter_fieldnames_model

with open(model_seed_csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames_model)
    writer.writeheader()
    for row in model_seed_results_rows:
        writer.writerow(row)

print(f"\nModel-seed check results written to {model_seed_csv_filename}")

# # #===========================================================================================
# # # PART 2: CV search-seed robustness check (runs second, separately)
# # #===========================================================================================
# # Model's own random_state held FIXED - only the RandomizedSearchCV seed
# # (which candidates get sampled) varies.
#
# FIXED_MODEL_SEED = 42
#
# search_seeds_to_test = [42, 7, 123]
#
# search_seed_results_rows = []
#
# regressor_pipeline = Pipeline(steps=[
#     ("preprocessing", preprocessing),
#     ("model", RandomForestRegressor(
#         random_state=FIXED_MODEL_SEED,
#         n_jobs=1,
#     )),
# ])
#
# for search_seed in search_seeds_to_test:
#
#     print(f"\n{'='*60}")
#     print(f"SEARCH SEED CHECK: search random_state = {search_seed}")
#     print(f"(model seed fixed at {FIXED_MODEL_SEED})")
#     print(f"{'='*60}")
#
#     random_search = RandomizedSearchCV(
#         estimator=regressor_pipeline,
#         param_distributions=param_dist,
#         n_iter=100,
#         cv=time_series_cv,
#         scoring='neg_mean_squared_error',
#         verbose=1,
#         random_state=search_seed,
#         n_jobs=-1
#     )
#
#     random_search.fit(training_input, regressor_training_answers)
#
#     print(f"\nSearch seed {search_seed} completed. Moving to next...\n")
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
#         cv_mse_for_this_candidate = -cv_results['mean_test_score'][idx]
#
#         candidate_pipeline = clone(regressor_pipeline)
#         candidate_pipeline.set_params(**params)
#         candidate_pipeline.fit(training_input, regressor_training_answers)
#
#         candidate_train_predictions = candidate_pipeline.predict(training_input)
#         candidate_test_predictions = candidate_pipeline.predict(test_input)
#
#         candidate_train_mse = mean_squared_error(regressor_training_answers, candidate_train_predictions)
#         candidate_train_rmse = candidate_train_mse ** 0.5
#         candidate_train_mae = mean_absolute_error(regressor_training_answers, candidate_train_predictions)
#         candidate_train_r2 = r2_score(regressor_training_answers, candidate_train_predictions)
#
#         candidate_test_mse = mean_squared_error(regressor_test_answers, candidate_test_predictions)
#         candidate_test_rmse = candidate_test_mse ** 0.5
#         candidate_test_mae = mean_absolute_error(regressor_test_answers, candidate_test_predictions)
#         candidate_test_r2 = r2_score(regressor_test_answers, candidate_test_predictions)
#
#         classification_metrics = classification_metrics_from_predictions(
#             test_actual_results, candidate_test_predictions
#         )
#
#         row = {
#             'search_random_state': search_seed,
#             'rank': rank,
#             'cv_mse': cv_mse_for_this_candidate,
#             'train_mse': candidate_train_mse,
#             'train_rmse': candidate_train_rmse,
#             'train_mae': candidate_train_mae,
#             'train_r2': candidate_train_r2,
#             'test_mse': candidate_test_mse,
#             'test_rmse': candidate_test_rmse,
#             'test_mae': candidate_test_mae,
#             'test_r2': candidate_test_r2,
#         }

#         row.update(classification_metrics)
#         row.update(params)
#
#         search_seed_results_rows.append(row)
#
#         print(f"\n--- Search seed {search_seed}, Rank {rank} (CV MSE: {cv_mse_for_this_candidate:.4f}) ---")
#         print(f"Params: {params}")
#         print(f"Train MAE: {candidate_train_mae:.4f}, Train RMSE: {candidate_train_rmse:.4f}, Train R2: {candidate_train_r2:.4f}")
#         print(f"Test MAE:  {candidate_test_mae:.4f}, Test RMSE:  {candidate_test_rmse:.4f}, Test R2:  {candidate_test_r2:.4f}")
#
# search_seed_csv_filename = "top5_rf_regressor_results_search_seed_check.csv"
#
# fixed_fieldnames_search = [
#     'search_random_state', 'rank', 'cv_mse',
#     'train_mse', 'train_rmse', 'train_mae', 'train_r2',
#     'test_mse', 'test_rmse', 'test_mae', 'test_r2',
#     'accuracy',
#     'A_precision', 'A_recall', 'A_f1',
#     'D_precision', 'D_recall', 'D_f1',
#     'H_precision', 'H_recall', 'H_f1',
# ]
# hyperparameter_fieldnames_search = [
#     k for k in search_seed_results_rows[0].keys() if k not in fixed_fieldnames_search
# ]
# fieldnames_search = fixed_fieldnames_search + hyperparameter_fieldnames_search
#
# with open(search_seed_csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
#     writer = csv.DictWriter(csv_file, fieldnames=fieldnames_search)
#     writer.writeheader()
#     for row in search_seed_results_rows:
#         writer.writerow(row)
#
# print(f"\nSearch-seed check results written to {search_seed_csv_filename}")
#
# print(f"\n{'='*60}")
# print("BOTH ROBUSTNESS CHECKS COMPLETE")
# print(f"{'='*60}")