import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier

from scipy.stats import spearmanr
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report

#---------------------------------------------------------------------------------------------------------
# evaluation - same RPS function and classification_report used throughout the rest of the project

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



#----------------------------------------------------------------------------------------------------------
classes_order = ['A', 'D', 'H']

# read in data

# read in dataset path
dataset = "Fotmob_Dataset/model_input_full_features_with_pi_ratings.csv"

odds = "Fotmob_Dataset/betting_odds_final_file.csv"

# this holds the actual dataset of 5 seasons
match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])

odds_data = pd.read_csv(odds, encoding="utf-8-sig", na_values=["N/A"])

# this converts the date column into YYYY-MM-DD format
match_data["date"] = pd.to_datetime(match_data["date"], format="%Y-%m-%d")

odds_data["date"] = pd.to_datetime(odds_data["date"], format="%Y-%m-%d")

# this sorts the matches by date so that they appear in the dataset chronologically. It also resets the
# original index associated with each row in favor of this new chronological index via .reset_index(drop=True)
match_data = match_data.sort_values("date").reset_index(drop=True)

odds_data = odds_data.sort_values("date").reset_index(drop=True)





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

odds_data = match_data[["date", "home_team", "away_team"]].merge(
    odds_data, on=["date", "home_team", "away_team"], how="left"
)

# safety check: if any fixture in match_data has no matching odds row, this raises loudly
# instead of silently proceeding with a misaligned or incomplete dataset
missing_odds = odds_data[["norm_prob_away", "norm_prob_draw", "norm_prob_home"]].isna().any(axis=1)
if missing_odds.any():
    raise ValueError(
        f"{missing_odds.sum()} fixture(s) in match_data have no matching odds row - "
        f"check date/team-name alignment between the two files."
    )

odds_data = odds_data.loc[:, ["norm_prob_away", "norm_prob_draw", "norm_prob_home"]]

rows_removed = initial_rows - len(match_data)

print(f"Removed {rows_removed} matches with incomplete rolling-average history "
      f"(each team's first match in the dataset, before any prior-form data "
      f"exists). {len(match_data)} matches remain.")


# creating the separation point for the train-test split
separation_point = int(len(match_data) * 0.8)

# creating a copy of the feature data columns
feature_data = match_data[feature_columns].copy()

odds_dataset = odds_data.copy()

# creating a copy of the match results column: H, D or A
match_results = match_data[classifier_output_column].copy()

# creating the training data
training_input = feature_data[:separation_point]

training_odds = odds_dataset[:separation_point]

# creating the testing data
test_input = feature_data[separation_point:]

testing_odds = odds_dataset[separation_point:]


# creating the training answers
classifier_training_answers = match_results[:separation_point]

# creating the test answers
classifier_test_answers = match_results[separation_point:]
#-----------------------------------------------------------------

class_freq = {'A':0,'D':0,'H':0}

for i in classifier_training_answers:
    match i:

        case "A":
            class_freq['A'] += 1

        case "D":
            class_freq['D'] += 1

        case "H":
            class_freq['H'] += 1


sum = class_freq['A'] + class_freq['D'] + class_freq['H']

for i in class_freq:
    class_freq[i] = round((class_freq[i] / sum) * 100, 3)
#---------------------------------------------------------------------------------------------------------
# Home-win baseline model: always predicts a home win. Frequency model: predictions based on training class
# frequencies

from sklearn.dummy import DummyClassifier

# strategy="constant" forces every single prediction to be the specified class, regardless of
# the input features
Home_win_model = DummyClassifier(strategy="constant", constant="H")

# strategy = "prior" results in predictions based on class frequency in the training set
frequency_model = DummyClassifier(strategy="prior")


# "fitting" here just records that every future prediction should be "H" - no real learning occurs
Home_win_model.fit(training_input, classifier_training_answers)
frequency_model.fit(training_input, classifier_training_answers)

# predicted class labels - every single one will be "H"
Home_win_predictions = Home_win_model.predict(test_input)
frequency_predictions = frequency_model.predict(test_input)
odds_predicted_class = np.array(classes_order)[np.argmax(testing_odds, axis=1)]


# predicted probability distribution - every row will be [0, 0, 1] for [A, D, H],
# i.e. 100% confidence in a home win, every time
Home_win_proba = Home_win_model.predict_proba(test_input)
frequency_proba = frequency_model.predict_proba(test_input)


# confirms the class order predict_proba's columns are in, so RPS is calculated correctly
print("DummyClassifier class order:", Home_win_model.classes_)


Home_win_rps = rps_score(
    classifier_test_answers.tolist(), Home_win_proba,
    classes_order=Home_win_model.classes_.tolist(),
)

frequency_rps = rps_score(
    classifier_test_answers.tolist(), frequency_proba,
    classes_order=frequency_model.classes_.tolist(),
)

odds_rps = rps_score(
    classifier_test_answers.tolist(), testing_odds.to_numpy(),
    classes_order=classes_order,
)


frequency_report = classification_report(classifier_test_answers, frequency_predictions)
Home_win_report = classification_report(classifier_test_answers, Home_win_predictions)
odds_report = classification_report(classifier_test_answers, odds_predicted_class)

print("\nFrequency ('training-set class distribution') classifier report:")
print(frequency_report)

print("\nBaseline ('always predict home win') classifier report:")
print(Home_win_report)

print("\nBetting-odds ('Bet365 implied probability') classifier report:")
print(odds_report)


print(f"Baseline RPS: {Home_win_rps:.4f}")
print(f"Frequency-baseline RPS: {frequency_rps:.4f}")
print(f"Betting-odds RPS: {odds_rps:.4f}")

print(class_freq)