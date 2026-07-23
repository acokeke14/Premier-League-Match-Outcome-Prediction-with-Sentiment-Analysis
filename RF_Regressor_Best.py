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