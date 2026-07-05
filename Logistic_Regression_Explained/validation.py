

# this script is meant to demonstrate the general idea behind validation using the full_example script

# validation is used to fine tune a model to optimize its predictive accuracy. The general approach is to
# split the initial dataset into three parts: training, validation, and test.

# you then train the model as normal on the training data and then use a for loop on the validation data
# with each loop having a unique tuning specification. You then store the accuracy associated with each
# loop for later comparison


# ---------------------------------------------------------
# 3. Split into training, validation, and test data
# ---------------------------------------------------------

# First split:
# 70% development data for training/validation
# 30% final test data, held back until the end
X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split:
# Split the development data into training and validation data.
# test_size=0.20 here means 20% of the 70% development data
# becomes validation data.
X_train, X_validation, y_train, y_validation = train_test_split(
    X_development,
    y_development,
    test_size=0.20,
    random_state=42,
    stratify=y_development
)


# This example uses a differing 'C' value. But you could instead investigate the implementation of
# different features, for example

for c_value in [0.1, 1.0, 10.0]:
    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            C=c_value,
            random_state=42,
            max_iter=1000
        ))
    ])

    model.fit(X_train, y_train)

# classification predictions for each datapoint in the validation dataset
    validation_predictions = model.predict(X_validation)

# calculates and stores accuracy for each loop
    validation_accuracy = accuracy_score(
        y_validation,
        validation_predictions
    )

    print(f"C={c_value}: validation accuracy = {validation_accuracy:.3f}")