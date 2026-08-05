
import numpy as np
import pandas as pd
import csv

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from sklearn.base import clone

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import randint

from sklearn.metrics import classification_report, make_scorer

# read in data

# read in dataset path
dataset = "Fotmob_Dataset/updated_model_input_full_features.csv"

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

# creating team name list variable for later one-hot-encoding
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


#-----------------------------------------------------------------------------------------------------