import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------
# 1. Load the Query worksheet from your Excel file
# ---------------------------------------------------------
data = pd.read_csv(
    "23_24_Arsenal_Clean.csv"
)

# Make sure matches are in chronological order
data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date").reset_index(drop=True)




print(data.head())
print()


# ---------------------------------------------------------
# 2. Define target and feature order
# ---------------------------------------------------------
# result contains:
# w = win
# d = draw
# l = loss
y = data["result"]

# Start with these two features
base_features = [
    "xG rolling avg",
    "xGA rolling avg"
]

# Add one of these features on each later loop
remaining_features = [
    "deep rolling avg",
    "ppda rolling avg"
]


# ---------------------------------------------------------
# 3. Create a chronological train/test split
# ---------------------------------------------------------
# 70% earlier matches for training
# 30% most recent matches for testing
split_point = int(len(data) * 0.70)

train_data = data.iloc[:split_point]
test_data = data.iloc[split_point:]

y_train = train_data["result"]
y_test = test_data["result"]

print(f"Training matches: {len(train_data)}")
print(f"Testing matches: {len(test_data)}")
print()


# ---------------------------------------------------------
# 4. Train a model for each feature set
# ---------------------------------------------------------
feature_labels = []
accuracies = []

current_features = base_features.copy()

# First loop: base features only
# Second loop: add deep rolling avg
# Third loop: add ppda rolling avg
for feature_to_add in [None] + remaining_features:

    if feature_to_add is not None:
        current_features.append(feature_to_add)

    # Select only the features currently being tested
    X_train = train_data[current_features]
    X_test = test_data[current_features]

    # Create preprocessing + logistic regression pipeline
    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Predict results for the later test matches
    predicted_classes = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predicted_classes)

    # Store the feature combination and its accuracy
    feature_label = " + ".join(current_features)

    feature_labels.append(feature_label)
    accuracies.append(accuracy)

    print(f"Features used: {feature_label}")
    print(f"Accuracy: {accuracy:.3f}")
    print()


# ---------------------------------------------------------
# 5. Print a summary table
# ---------------------------------------------------------
results_table = pd.DataFrame({
    "features_used": feature_labels,
    "accuracy": accuracies
})

print("Feature-set accuracy summary:")
print(results_table)
print()


# ---------------------------------------------------------
# 6. Plot the accuracies
# ---------------------------------------------------------
plt.figure(figsize=(12, 6))

plt.plot(feature_labels, accuracies, marker="o")

plt.title("Logistic Regression Accuracy by Rolling-Average Feature Set")
plt.xlabel("Features included in model")
plt.ylabel("Test accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")

# Add the accuracy value above each point
for feature_label, accuracy in zip(feature_labels, accuracies):
    plt.annotate(
        f"{accuracy:.3f}",
        (feature_label, accuracy),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center"
    )

plt.tight_layout()
plt.show()