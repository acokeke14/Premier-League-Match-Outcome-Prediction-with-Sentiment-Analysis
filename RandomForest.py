import numpy as np
import pandas as pd
import matplotlib as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score)

dataset = "Fotmob_Dataset/model_input.csv"

# load csv. The date column is assumed to be sorted in chronological order already
match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])

# Ensure date column is datetime data type for appropriate chronological sorting
match_data["date"] = pd.to_datetime(match_data["date"], format="%d/%m/%Y")

# Sort matches by chronological order. Makes sure index is in line with this chronological ordering
match_data = match_data.sort_values("date").reset_index(drop=True)



# Create the two prediction targets. Result classifier and Goal difference calculation

classifier_output_column = "full_time_result"      # values: "H", "D", or "A"

copy = match_data.copy()

match_data["goal_difference"] = (
    copy["home_score"] - copy["away_score"]
)
regressor_output_column = "goal_difference"




#  Decide which columns are features (inputs) vs which must be excluded
# do i need to add home team and away team here?
excluded_columns = ["home_score", "away_score", "full_time_result","season", "match_id", "date",
                    "goal_difference"]


feature_columns = []

for feature in match_data.columns:
    if feature not in excluded_columns:
        feature_columns.append(feature)


# Team names are text ("Liverpool", "Arsenal"...), everything else is a number.
team_name_columns = ["home_team", "away_team"]

numeric_stat_columns = []

for numeric_col in feature_columns:
    if numeric_col not in team_name_columns:
        numeric_stat_columns.append(numeric_col)


# Remove matches with incomplete rolling-average history. Every time a new team enters the premier league,
# for a new season, they will initially have incomplete rolling average data. This code addresses that issue.

rows_before_cleaning = len(match_data)

# drops any columns containing incomplete information in the numeric stat columns
match_data = match_data.dropna(subset=numeric_stat_columns).reset_index(drop=True)
rows_removed = rows_before_cleaning - len(match_data)

print(f"Removed {rows_removed} matches with incomplete rolling-average history "
      f"(each team's first match in the dataset, before any prior-form data "
      f"exists). {len(match_data)} matches remain.")

# Build the final input features and the two prediction targets (goal difference and match result)
features = match_data[feature_columns].copy()
match_result = match_data[classifier_output_column].copy()
goal_difference = match_data[regressor_output_column].copy()


#  Split into a training set and testing set. 80/20 split

train_test_split_point = int(len(match_data) * 0.8)


features_train = features.iloc[:train_test_split_point] # feature columns training set
features_test = features.iloc[train_test_split_point:] # feature columns testing set

match_result_train = match_result.iloc[:train_test_split_point]
match_result_test = match_result.iloc[train_test_split_point:]

goal_difference_train = goal_difference.iloc[:train_test_split_point]
goal_difference_test = goal_difference.iloc[train_test_split_point:]


#  Set up preprocessing
# Team names need to be converted into numbers before a Random Forest can use
# them. OneHotEncoder turns each team into its own on/off (1/0) column

preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", "passthrough", numeric_stat_columns),
    ("team_names", OneHotEncoder(handle_unknown="ignore"), team_name_columns),
])


#  creating the pipeline. This chains together the preprocessing and the model creation

classifier_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", RandomForestClassifier(
        n_estimators=500,      # number of decision trees in the forest
        min_samples_leaf=2,    # avoids trees splitting down to single, noisy examples
        random_state=42,       # makes results reproducible
        n_jobs=-1,              # use all available CPU cores
        class_weight="balanced",  # accounts for uneven numbers of H/D/A results
    )),
])

# trains model
classifier_pipeline.fit(features_train, match_result_train)

# generates predictions on test data
predicted_result = classifier_pipeline.predict(features_test)

# p = predicted_result.tolist()[0:10]
# print(p)
# e = match_data[classifier_output_column].tolist()[0:10]
# print(e)
#
# if len(p) == len(e):
#     print("prediction and actual results arrays are same size....")
#     for i in range(len(p)):
#        intermediate =  (p[i] - e[i]) ** 2
#
# else:
#     print("prediction and results arrays are not the same size...")




print(classifier_pipeline.classes_)# determines order

# creates variable for prob dist of data in test set
prob_dist = classifier_pipeline.predict_proba(features_test)#[0:10]
test_data_prediction = classifier_pipeline.predict(features_test)#[0:10]


#print(prob_dist)

# actual output column
e = match_result_test.tolist()#[0:10]
#print(f"actual test data outputs: {e}")
#print(f"predictions on test data: {test_data_prediction}")


encode_list = []
for j in e:
    match j:
        case 'A':
            encode_list.append([1, 0, 0])
        case 'D':
            encode_list.append([0, 1, 0])

        case 'H':
            encode_list.append([0, 0, 1])

#print(encode_list)
k  = 3
RPS_list = []
# iterating through entire set of fixtures in test data set
for m in range(len(prob_dist)):
    cum_pred = 0
    cum_actual = 0
    total = 0
    # iterating through the actual distribution for each feature and associated one hot encoding
    for n in range(k):
        cum_pred += prob_dist[m][n]
        cum_actual += encode_list[m][n]
        total += (cum_pred - cum_actual) ** 2

    RPS = float(total/(k-1))
    RPS_list.append(RPS)
    total  = 0

overall_mean_RPS = sum(RPS_list)/len(RPS_list)
print(f"Mean RPS across test set of {len(RPS_list)} matches is: {overall_mean_RPS:.4f}")


# calculating RPS by class i.e. RPS for all H games, D, games, A games, etc....

RPS_by_class = {"H": [], "D":[], "A": []}

# adding each rps score to the relevant section of the dictionary depending on the result it belongs to
for actual, rps in zip(e, RPS_list):
    RPS_by_class[actual].append(rps)

# outputting the mean score associated with each match outcome in the test data
for match_outcome, rps_scores in RPS_by_class.items():
    mean_rps = np.mean(rps_scores)
    print(f"Mean RPS when actual result = {match_outcome}: {mean_rps:.4f} "
          f"({len(rps_scores)} matches)")

# print("\n===== RANDOM FOREST CLASSIFIER: predicting match result (H/D/A) =====")
# print(f"Accuracy: {accuracy_score(match_result_test, predicted_result):.3f}")
# print("\nClassification report:")
# print(classification_report(match_result_test, predicted_result))
#
# result_labels_sorted = sorted(match_result.unique())
# print("Confusion matrix (rows = actual result, columns = predicted result)")
# print("Label order:", result_labels_sorted)
# print(confusion_matrix(match_result_test, predicted_result, labels=result_labels_sorted))
#
#
# # creating the regressor model pipeline
#
# regressor_pipeline = Pipeline(steps=[
#     ("preprocessing", preprocessing),
#     ("model", RandomForestRegressor(
#         n_estimators=500,
#         min_samples_leaf=2,
#         random_state=42,
#         n_jobs=-1,
#     )),
# ])
#
# # training the regressor model
# regressor_pipeline.fit(features_train, goal_difference_train)
#
# # using the model to make predictions. This is an array of predicted goal differences for the last 20% of data
# predicted_goal_difference = regressor_pipeline.predict(features_test)
#
# # calculating evaluation metrics
# mean_absolute_error_value = mean_absolute_error(goal_difference_test, predicted_goal_difference)
# root_mean_squared_error_value = mean_squared_error(goal_difference_test, predicted_goal_difference) ** 0.5
# r_squared_value = r2_score(goal_difference_test, predicted_goal_difference)
#
# print("\n===== RANDOM FOREST REGRESSOR: predicting goal difference =====")
# print(f"Mean Absolute Error:      {mean_absolute_error_value:.3f}")
# print(f"Root Mean Squared Error:  {root_mean_squared_error_value:.3f}")
# print(f"R-squared:                {r_squared_value:.3f}")
#
#
# # Turn a predicted goal difference into a match result
#
# def goal_difference_to_result(predicted_difference):
#     if predicted_difference > 0.25:
#         return "H"
#     elif predicted_difference < -0.25:
#         return "A"
#     return "D"
#
# # applies the implied result of the goal difference to the array of predicted goal differences
# implied_result = []
#
# for value in predicted_goal_difference:
#     implied_result.append(goal_difference_to_result(value))
#
#
# implied_result_accuracy = accuracy_score(
#     match_result_test.values, implied_result
# )
# print(f"\nMatch-outcome accuracy implied by the regressor's goal-difference "
#       f"predictions: {implied_result_accuracy:.3f}")
#
#
# # feature importance section.
#
# # this allows for better labelling in feature importance
# one_hot_team_column_names = list(
#     classifier_pipeline.named_steps["preprocessing"]
#     .named_transformers_["team_names"]
#     .get_feature_names_out(team_name_columns)
# )
#
# all_feature_names_after_encoding = numeric_stat_columns + one_hot_team_column_names
#
# # function to produce list of most important features to each model
# def print_most_important_features(pipeline, model_label, how_many=10):
#
# # pulls feature importance scores from the relevant model
#     importance_scores = pipeline.named_steps["model"].feature_importances_
#
#     # figures out which features are most important and sorts them
#     ranked_indices = np.argsort(importance_scores)[::-1][:how_many]
#
#     print(f"\nTop {how_many} most important features - {model_label}")
#
#     for index in ranked_indices:
#         feature_name = all_feature_names_after_encoding[index]
#         score = importance_scores[index]
#         print(f"  {feature_name:45s} {score:.4f}")
#
#
# print_most_important_features(classifier_pipeline, "Classifier")
# print_most_important_features(regressor_pipeline, "Regressor")