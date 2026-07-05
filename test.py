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
#data = data.iloc[:, 2:]

feature_names = [
    "xG rolling avg",
    "xGA rolling avg",
    "deep rolling avg",
    "ppda rolling avg"
]

# this contains the data available to the model before each match
X1 = data[feature_names]

# this contains the answer that the model is trying to learn. i.e. whether or not
# the home team actually won
y = data["Arsenal_Win"]

print("Dataset:")
print(data)

print("Adjusted Dataset:")
print(X1)