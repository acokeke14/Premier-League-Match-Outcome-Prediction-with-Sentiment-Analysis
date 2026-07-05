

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