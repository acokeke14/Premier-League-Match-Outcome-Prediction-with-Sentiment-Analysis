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

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#---------------------------------------------------------------------------------------------------------
# data processing: load in csv, make sure it can be read, Sort fixtures so that they are in chronological
# order, break up csv into appropriate columns that can be fed into the pipeline/model.

dataset = "Fotmob_Dataset/model_input.csv"

match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])

match_data["date"] = pd.to_datetime(match_data["date"], format="%d/%m/%Y")
match_data = match_data.sort_values("date").reset_index(drop=True)

# adding a goal difference column for the regression model
match_data["goal_difference"] = match_data["home_score"] - match_data["away_score"]
regressor_output_column = "goal_difference"

#  Decide which columns are features vs which must be excluded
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

# split data into training and testing set. 80/20 split
separation_point = int(len(match_data) * 0.8)

training_input = feature_data[:separation_point]
test_input = feature_data[separation_point:]

regressor_training_answers = goal_differences[:separation_point]
regressor_test_answers = goal_differences[separation_point:]

#---------------------------------------------------------------------------------------------------------
# preprocessing: passthrough numeric stats, one-hot encode team names

preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", "passthrough", numeric_stat_columns),
    ("team_names", OneHotEncoder(handle_unknown="ignore"), team_name_columns),
])

#  creating the regressor pipeline. This chains together the preprocessing and the model creation

regressor_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", RandomForestRegressor(
        random_state=42,       # makes results reproducible
        n_jobs=-1,              # use all available CPU cores
    )),
])

#------------------------------------------------------------------------------------------------------
# next step is to define the relevant parameters for cross-validation

param_dist = {
    'model__n_estimators': randint(100, 600),          # number of trees
    'model__max_depth': [3, 5, 7],                      # max depth
    'model__min_samples_split': randint(2, 20),         # minimum samples at a node required to split it
    'model__min_samples_leaf': randint(5, 15),          # minimum samples required at a leaf
    'model__max_features': ['sqrt', 'log2', 0.5, None],
    'model__min_impurity_decrease': [0.0, 0.0005, 0.001, 0.005],
    'model__bootstrap': [True],
    'model__criterion': ["squared_error", "absolute_error", "friedman_mse"],
    'model__max_samples': [0.5, 0.7, 0.9, None],
}

# ------------------------------------------------------------------
# Multi-seed setup
# ------------------------------------------------------------------

seeds_to_test = [42, 7, 123]  # add/remove seeds here as needed

time_series_cv = TimeSeriesSplit(n_splits=5)

# class balance check is not relevant for regression (goal_difference is continuous, not categorical)
# so it has been omitted here.

# this will accumulate rows across ALL seeds before writing to CSV once at the end
all_seeds_results_rows = []

for seed in seeds_to_test:

    print(f"\n{'='*60}")
    print(f"RUNNING SEARCH FOR SEED = {seed}")
    print(f"{'='*60}")

    random_search = RandomizedSearchCV(
        estimator=regressor_pipeline,
        param_distributions=param_dist,
        n_iter=100,
        cv=time_series_cv,
        scoring='neg_mean_squared_error',   # lower MSE is better; sklearn negates internally
        verbose=1,
        random_state=seed,
        n_jobs=-1
    )

    random_search.fit(training_input, regressor_training_answers)

    print(f"\nSeed {seed} completed. Moving to next seed...\n")

    # ------------------------------------------------------------------
    # Extract top 5 candidates by CV MSE for THIS seed
    # ------------------------------------------------------------------

    cv_results = random_search.cv_results_
    n_candidates = len(cv_results['mean_test_score'])

    candidate_scores = [(i, cv_results['mean_test_score'][i]) for i in range(n_candidates)]
    candidate_scores.sort(key=lambda x: x[1], reverse=True)  # highest (least negative) = lowest MSE

    top_5_indices = [idx for idx, score in candidate_scores[:5]]

    for rank, idx in enumerate(top_5_indices, start=1):
        params = cv_results['params'][idx]
        cv_mse_for_this_candidate = -cv_results['mean_test_score'][idx]  # un-negate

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

        row = {
            'seed': seed,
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
        row.update(params)

        all_seeds_results_rows.append(row)

        print(f"\n--- Seed {seed}, Rank {rank} (CV MSE: {cv_mse_for_this_candidate:.4f}) ---")
        print(f"Params: {params}")
        print(f"Train MAE: {candidate_train_mae:.4f}, Train RMSE: {candidate_train_rmse:.4f}, Train R2: {candidate_train_r2:.4f}")
        print(f"Test MAE:  {candidate_test_mae:.4f}, Test RMSE:  {candidate_test_rmse:.4f}, Test R2:  {candidate_test_r2:.4f}")

# ------------------------------------------------------------------
# Write ALL seeds' results to a single CSV
# ------------------------------------------------------------------

csv_filename = "top5_rf_regressor_results_multiseed.csv"

fixed_fieldnames = [
    'seed', 'rank', 'cv_mse',
    'train_mse', 'train_rmse', 'train_mae', 'train_r2',
    'test_mse', 'test_rmse', 'test_mae', 'test_r2',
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

print(f"\nAll seeds' top 5 results written to {csv_filename}")