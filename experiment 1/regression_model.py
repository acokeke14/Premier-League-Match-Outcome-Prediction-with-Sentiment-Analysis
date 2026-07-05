import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------
data = pd.read_csv("matches.csv")

# Target column
y = data["home_win"]

# ---------------------------------------------------------
# 2. Define feature order
# ---------------------------------------------------------
# The model begins with home_form and away_form.
# Each loop adds the next feature in this list.
base_features = ["home_form", "away_form"]

remaining_features = [
    "home_injuries",
    "sentiment_score"
]

# ---------------------------------------------------------
# 3. Create one train/test split
# ---------------------------------------------------------
# We split row indices rather than feature values so that every
# model is tested using exactly the same matches.
train_indices, test_indices = train_test_split(
    data.index,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Store results for the graph
feature_labels = []
accuracies = []

# Start with only home_form and away_form
current_features = base_features.copy()

# We want to evaluate:
# - base features only
# - base features + first remaining feature
# - base features + first and second remaining features
for feature_to_add in [None] + remaining_features:

    # Add the next feature after the first loop
    if feature_to_add is not None:
        current_features.append(feature_to_add)

    # Select the current features for training and testing
    X_train = data.loc[train_indices, current_features]
    X_test = data.loc[test_indices, current_features]

    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    # ---------------------------------------------------------
    # 4. Create and train logistic regression pipeline
    # ---------------------------------------------------------
    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    # ---------------------------------------------------------
    # 5. Make predictions and calculate accuracy
    # ---------------------------------------------------------
    predicted_classes = model.predict(X_test)
    accuracy = accuracy_score(y_test, predicted_classes)

    # Store a readable feature-combination label and accuracy
    feature_label = " + ".join(current_features)

    feature_labels.append(feature_label)
    accuracies.append(accuracy)

    print(f"Features used: {feature_label}")
    print(f"Accuracy: {accuracy:.3f}")
    print()


# ---------------------------------------------------------
# 6. Create a results table
# ---------------------------------------------------------
results_table = pd.DataFrame({
    "features_used": feature_labels,
    "accuracy": accuracies
})

print("Summary table:")
print(results_table)


# ---------------------------------------------------------
# 7. Plot accuracy against feature combinations
# ---------------------------------------------------------
plt.figure(figsize=(11, 6))

plt.plot(feature_labels, accuracies, marker="o")

plt.title("Logistic Regression Accuracy by Feature Set")
plt.xlabel("Features included in model")
plt.ylabel("Test accuracy")

plt.ylim(0, 1)

plt.xticks(rotation=20, ha="right")

plt.tight_layout()
plt.show()