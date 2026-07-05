import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# 1. Load the dataset
# ---------------------------------------------------------
data = pd.read_csv("23_24_Arsenal_Clean.csv")

# Create binary target:
# 1 = Arsenal win
# 0 = draw or Arsenal loss

# basically says that if the value in the "result" column is "w", then convert it to 1. Else convert
# it to 0 (False)
data["Arsenal_Win"] = (data["result"].str.lower() == "w").astype(int)

# removes redundant data columns in "data" variable
data = data.iloc[:, 2:]

print("Dataset:")
print(data)
print()


# ---------------------------------------------------------
# 2. Separate input features (X) and target outcome (y)
# ---------------------------------------------------------
feature_names = [
    "xG rolling avg",
    "xGA rolling avg",
    "deep rolling avg",
    "ppda rolling avg"
]

# this contains the data available to the model before each match
X = data[feature_names]

# this contains the answer that the model is trying to learn. i.e. whether or not
# the home team actually won
y = data["Arsenal_Win"]


# ---------------------------------------------------------
# 3. Split into training and test data. splits data and output (home win column) into training
# and test groups
# ---------------------------------------------------------
# stratify=y helps keep a similar balance of home wins / non-wins
# in both subsets.


# The model learns from x_train, and y_train. together, these make up the training data
# that is available to the model

# testing is then conducted on x_test data and the results are then compared to y_test

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# ---------------------------------------------------------
# 4. Create the model pipeline. implementing pipelining means that coefficients
# are similar in size for each feature, despite the difference in size in the raw data
# ---------------------------------------------------------
# StandardScaler scales each feature before logistic regression.
# Pipeline ensures the scaler is fitted only on training data,
# helping avoid data leakage.
model = Pipeline(steps=[
    ("scaler", StandardScaler()),

    ("logistic_regression", LogisticRegression(
        random_state=42,
        max_iter=1000 # max no. iterations to learn the optimal coefficient values
    )),
])


# ---------------------------------------------------------
# 5. Train the model. This is where the algorithm learns
# coefficient values for each feature. this uses regularization
# by default to discourage the use of extreme coefficients
# ---------------------------------------------------------


# the associated optimization process used for training is the default:
# l-bfgs. All logistic regression processes look to minimise the log-loss function for each datapoint
model.fit(X_train, y_train)


# ---------------------------------------------------------
# 6. Make predictions on unseen test data
# ---------------------------------------------------------
predicted_result = model.predict(X_test)

# two parts to this. "predicted_probabilities = model.predict_proba(X_test)"
# which creates the predicted probabilities associated with each class in the test data.
# since there are two classes, it returns two columns. the labels associated with each column via:
# print(model.named_steps["logistic_regression"].classes_)

# "[:, 1]" which selects the probabilities associated with class label 1 (column 2)
# in this case, this refers to the "home win" class
predicted_Arsenal_win_probabilities = model.predict_proba(X_test)[:, 1]

#


# ---------------------------------------------------------
# 7. Display test-set results
# ---------------------------------------------------------
# creates a copy of the test data that can be used as a results table
results = X_test.copy()

# adds a column to the test data copy that shows the actual match result
# (since y_test is the actual match result associated with the test data)
results["actual_result"] = y_test

# this adds a column to the results table that shows the predicted classes
results["predicted_result"] = predicted_result

# this adds a column to the results table that shows the predicted probabilities
# associated with a home win and rounds it to 3dp
results["predicted_Arsenal_win_probability"] = predicted_Arsenal_win_probabilities.round(3)

print("Test-set predictions:")
print(results)
print()

# accuracy score compares row by row if the predictions were correct or not
# and then calculates an overall accuracy score
print("Accuracy:")
print(round(accuracy_score(y_test, predicted_result), 3))
print()

print("Classification report:")
print(classification_report(y_test, predicted_result, zero_division=0))

# classification report contains more useful information about the performance of the
# model

'''
| Measure   | Meaning                                                           |
| --------- | ----------------------------------------------------------------- |
| Precision | When the model predicted a class, how often was it correct?       |
| Recall    | Of all real examples of a class, how many did the model identify? |
| F1-score  | A balance between precision and recall                            |
| Support   | Number of actual test examples in that class                      |
'''

# ---------------------------------------------------------
# 8. View learned coefficients
# ---------------------------------------------------------
# accesses the "logistic regression" step of "model" pipeline
# and assigns it to the variable "logistic_model"
logistic_model = model.named_steps["logistic_regression"]

"""
as written above, this pipeline has two stages - scaler and logistic_regression

model = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(...))
])

"""

# creates a pandas table with two columns: the feature names and the learned coefficient
# associated with each feature
coefficients = pd.DataFrame({
    "feature": feature_names,
    "coefficient": logistic_model.coef_[0] # index is specified as coefficients are of form [[ b0 b1... ]]
})

print("Learned coefficients:")
print(coefficients.sort_values("coefficient", ascending=False)) # sorts table by coefficients in descending
                                                                    # order
print()

# prints intercept value
print("Intercept:")
print(logistic_model.intercept_[0])


# ---------------------------------------------------------
# 9. Predict an upcoming match
# ---------------------------------------------------------
# creates data for one match
upcoming_match = pd.DataFrame([{
    "xG rolling avg": 5,
    "xGA rolling avg": 0.1,
    "deep rolling avg": 14,
    "ppda rolling avg":3
}])

# selects the probability from the first row, second column (which refers to an arsenal win). note that
# there is only one row in this case

probability_Arsenal_win = model.predict_proba(upcoming_match)[0, 1]
predicted_result = model.predict(upcoming_match)[0] # selects the first and only item from the column of
                                                    # predicted results

print()
print("Upcoming match prediction:")
print(upcoming_match)

# prints number as a percentage
print(f"Predicted probability of Arsenal win: {probability_Arsenal_win:.1%}")

if predicted_result == 1:
    print("Predicted class: Arsenal win")
else:
    print("Predicted class: No Arsenal win")