'''

(XGBoost): Base vs LLM vs VADER  →  Friedman → Wilcoxon (all 3 pairs) → BH
(RF):      Base vs LLM vs VADER  →  Friedman → Wilcoxon (all 3 pairs) → BH

Baseline comparisons are now BH-corrected separately within each model's own
group of 3 (RF's 3, XGBoost's 3, LR's 3), rather than jointly across all 9 at
once. Model-vs-model comparisons (RF vs XGBoost, RF vs LR, LR vs XGBoost) are
reported as raw p-values only, unchanged - they sit outside any single model's
baseline-comparison family.

'''
#------------------------------------------------------------------------------------------------------

# importing relevant modules

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
#-------------------------------------------------------------------------------------------------------------

# regular RPS function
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

# RPS per match function
def rps_per_match(y_true, y_proba, classes_order):
    # identical calculation to rps_score, but returns every individual match's RPS value rather
    # than collapsing them to a mean - this is what wilcoxon() needs as its input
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
    return np.array(rps_list)

#-------------------------------------------------------------------------------------------------------------

classes_order = ['A', 'D', 'H']

# read in data - same pattern as the evaluation metrics script. This reads in Bet365 odds data as well as
# the feature set data

dataset = "Fotmob_Dataset/model_input_full_features_with_pi_ratings.csv"
odds_path = "Fotmob_Dataset/betting_odds_final_file.csv"

match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])
odds_data = pd.read_csv(odds_path, encoding="utf-8-sig", na_values=["N/A"])

match_data["date"] = pd.to_datetime(match_data["date"], format="%Y-%m-%d")
odds_data["date"] = pd.to_datetime(odds_data["date"], format="%Y-%m-%d")

match_data = match_data.sort_values("date").reset_index(drop=True)
odds_data = odds_data.sort_values("date").reset_index(drop=True)

classifier_output_column = "full_time_result"

excluded_columns = [
    "home_score", "away_score", "full_time_result", "season", "match_id", "date",
    "is_matchweek1",
    "home_sentiment_vader", "away_sentiment_vader",
    "home_sentiment_llm", "away_sentiment_llm",
]

team_name_columns = ["home_team", "away_team"]

feature_columns = [col for col in match_data.columns if col not in excluded_columns]
numeric_stat_columns = [col for col in feature_columns if col not in team_name_columns]

initial_rows = len(match_data)
match_data = match_data.dropna(subset=numeric_stat_columns).reset_index(drop=True)

# aligning odds_data to match_data by fixture key
odds_data = match_data[["date", "home_team", "away_team"]].merge(
    odds_data, on=["date", "home_team", "away_team"], how="left"
)
missing_odds = odds_data[["norm_prob_away", "norm_prob_draw", "norm_prob_home"]].isna().any(axis=1)
if missing_odds.any():
    raise ValueError(
        f"{missing_odds.sum()} fixture(s) in match_data have no matching odds row - "
        f"check date/team-name alignment between the two files."
    )
odds_data = odds_data.loc[:, ["norm_prob_away", "norm_prob_draw", "norm_prob_home"]]

rows_removed = initial_rows - len(match_data)
print(f"Removed {rows_removed} matches with incomplete rolling-average history. "
      f"{len(match_data)} matches remain.")

separation_point = int(len(match_data) * 0.8)

feature_data = match_data[feature_columns].copy()
LR_feature_columns = [col for col in feature_columns if col not in team_name_columns]
LR_data = match_data[LR_feature_columns].copy()
odds_dataset = odds_data.copy()
match_results = match_data[classifier_output_column].copy()

training_input = feature_data[:separation_point]
test_input = feature_data[separation_point:]

LR_training_input = LR_data[:separation_point]
LR_testing_input = LR_data[separation_point:]

training_odds = odds_dataset[:separation_point]
testing_odds = odds_dataset[separation_point:]

classifier_training_answers = match_results[:separation_point]
classifier_test_answers = match_results[separation_point:]

# safety check
print(f"len(classifier_test_answers): {len(classifier_test_answers)}, "
      f"len(testing_odds): {len(testing_odds)}")
#------------------------------------------------------------------------------------------------------------

#---------------------------------------------------------------------------------------------------------
# preprocessing: passthrough numeric stats, ordinal-encode team names

preprocessing = ColumnTransformer(transformers=[
    ("numeric_stats", "passthrough", numeric_stat_columns),
    ("team_names", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), team_name_columns),
])

LR_preprocessing = RobustScaler()


#---------------------------------------------------------------------------------------------------------
# Random Forest - final recurrence-selected configuration

rf_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", RandomForestClassifier(
        n_estimators=279,
        max_depth=7,
        min_samples_split=10,
        min_samples_leaf=12,
        max_features=0.5,
        min_impurity_decrease=0.005,
        bootstrap=True,
        max_samples=0.7,
        criterion='entropy',
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )),
])

rf_pipeline.fit(training_input, classifier_training_answers)
rf_test_proba = rf_pipeline.predict_proba(test_input)

# RandomForestClassifier sorts string class labels alphabetically by default - confirming this
# matches classes_order = ['A', 'D', 'H'] rather than assuming it
print("RF classes_ order:", rf_pipeline.named_steps["model"].classes_)

#---------------------------------------------------------------------------------------------------------
# XGBoost - final recurrence-selected configuration

label_encoder = LabelEncoder()
label_encoder.fit(classifier_training_answers)
classifier_training_answers_encoded = label_encoder.transform(classifier_training_answers)
classifier_test_answers_encoded = label_encoder.transform(classifier_test_answers)

print("Label encoder classes:", label_encoder.classes_)  # expect ['A' 'D' 'H'] -> [0, 1, 2]

xgb_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessing),
    ("model", XGBClassifier(
        n_estimators=226,
        max_depth=3,
        learning_rate=0.017352,
        subsample=0.5,
        colsample_bytree=0.9,
        min_child_weight=7,
        gamma=0.1,
        reg_alpha=0.5,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=3,
        random_state=42,
        n_jobs=1,
    )),
])

sample_weights = compute_sample_weight(class_weight="balanced", y=classifier_training_answers_encoded)

xgb_pipeline.fit(
    training_input, classifier_training_answers_encoded,
    model__sample_weight=sample_weights,
)
xgb_test_proba = xgb_pipeline.predict_proba(test_input)

#---------------------------------------------------------------------------------------------------------


LR_pipeline = Pipeline(steps=[
    ("preprocessing", LR_preprocessing),
    ("model", LogisticRegression(
        C=0.056605,
        l1_ratio=0.765096,
        solver="saga",
        tol=1e-3,
        max_iter=10000,
        class_weight="balanced",
        random_state=42,
    )),
])

LR_pipeline.fit(LR_training_input, classifier_training_answers)
LR_test_proba = LR_pipeline.predict_proba(LR_testing_input)

#---------------------------------------------------------------------------------------------------------
# baselines: home-only, frequency, and betting odds

home_win_model = DummyClassifier(strategy="constant", constant="H")
frequency_model = DummyClassifier(strategy="prior")

home_win_model.fit(training_input, classifier_training_answers)
frequency_model.fit(training_input, classifier_training_answers)

home_win_test_proba = home_win_model.predict_proba(test_input)
frequency_test_proba = frequency_model.predict_proba(test_input)

print("Home-win model classes_ order:", home_win_model.classes_)
print("Frequency model classes_ order:", frequency_model.classes_)

# betting-odds "model" has no fitting step - Bet365's own implied probabilities are used directly
# as its prediction. testing_odds columns are already ["norm_prob_away", "norm_prob_draw",
# "norm_prob_home"], matching classes_order = ['A', 'D', 'H']
odds_test_proba = testing_odds.to_numpy()


#---------------------------------------------------------------------------------------------------------
# per-match RPS for each of the 5 things being compared

# RF, home-win, frequency, and betting-odds all pair with the ORIGINAL string labels
# (classifier_test_answers), since none of them went through label encoding
rf_per_match = rps_per_match(classifier_test_answers.tolist(), rf_test_proba, classes_order=classes_order)
home_win_per_match = rps_per_match(classifier_test_answers.tolist(), home_win_test_proba, classes_order=classes_order)
frequency_per_match = rps_per_match(classifier_test_answers.tolist(), frequency_test_proba, classes_order=classes_order)
odds_per_match = rps_per_match(classifier_test_answers.tolist(), odds_test_proba, classes_order=classes_order)
LR_per_match = rps_per_match(classifier_test_answers.tolist(), LR_test_proba, classes_order=classes_order)

# XGBoost pairs with the ENCODED labels (0/1/2), since that's what it was trained and evaluated
# against - classes_order becomes [0, 1, 2] here rather than ['A','D','H']
classes_order_encoded = [0, 1, 2]
xgb_per_match = rps_per_match(classifier_test_answers_encoded.tolist(), xgb_test_proba, classes_order=classes_order_encoded)

# sanity check - all five arrays must be the same length (374), and correspond to the exact
# same 374 matches in the exact same order, or the pairwise Wilcoxon tests below would be
# silently comparing mismatched matches against each other
print("Lengths:", len(rf_per_match), len(xgb_per_match), len(home_win_per_match),
      len(frequency_per_match), len(odds_per_match), len(LR_per_match))

# mean of each per-match array should reproduce the same overall RPS you'd get from rps_score -

print("RF mean RPS:", rf_per_match.mean())
print("XGB mean RPS:", xgb_per_match.mean())
print("Home-win mean RPS:", home_win_per_match.mean())
print("Frequency mean RPS:", frequency_per_match.mean())
print("Betting-odds mean RPS:", odds_per_match.mean())
print("LR mean RPS:", LR_per_match.mean())
#---------------------------------------------------------------------------------------------------------
# comparisons, grouped by model - baseline comparisons for each model are BH-corrected within that
# model's own group of 3, rather than jointly across all three models' baseline comparisons at once.

model_vs_model_comparisons = {
    "RF vs XGBoost": (rf_per_match, xgb_per_match),
    "RF vs LR": (rf_per_match, LR_per_match),
    "LR vs XGBoost": (LR_per_match, xgb_per_match),
}

baseline_comparisons_by_model = {
    "RF": {
        "RF vs Home-Only": (rf_per_match, home_win_per_match),
        "RF vs Frequency": (rf_per_match, frequency_per_match),
        "RF vs Betting Odds": (rf_per_match, odds_per_match),
    },
    "XGB": {
        "XGB vs Home-Only": (xgb_per_match, home_win_per_match),
        "XGB vs Frequency": (xgb_per_match, frequency_per_match),
        "XGB vs Betting Odds": (xgb_per_match, odds_per_match),
    },
    "LR": {
        "LR vs Home-Only": (LR_per_match, home_win_per_match),
        "LR vs Frequency": (LR_per_match, frequency_per_match),
        "LR vs Betting Odds": (LR_per_match, odds_per_match),
    },
}

#---------------------------------------------------------------------------------------------------------
# model-vs-model comparisons: raw p-values only, no correction applied

model_vs_model_names = []
model_vs_model_statistics = []
model_vs_model_raw_p = []

for name, (array_a, array_b) in model_vs_model_comparisons.items():
    statistic, p_value = wilcoxon(array_a, array_b)
    model_vs_model_names.append(name)
    model_vs_model_statistics.append(statistic)
    model_vs_model_raw_p.append(p_value)
    print(f"{name}: statistic={statistic:.4f}, raw p-value={p_value:.4f}")

# willcoxon defaults to a two-sided test given this investigation is about whether there is a difference
# in 'either direction'

model_vs_model_df = pd.DataFrame({
    "comparison": model_vs_model_names,
    "wilcoxon_statistic": model_vs_model_statistics,
    "raw_p_value": model_vs_model_raw_p,
})

#---------------------------------------------------------------------------------------------------------
# baseline comparisons: BH correction applied separately within each model's own group of 3

all_baseline_results = []

for model_name, comparisons in baseline_comparisons_by_model.items():

    comparison_names = []
    raw_p_values = []
    wilcoxon_statistics = []

    # looping through this model's own set of 3 baseline comparisons
    for name, (array_a, array_b) in comparisons.items():
        statistic, p_value = wilcoxon(array_a, array_b)
        comparison_names.append(name)
        wilcoxon_statistics.append(statistic)
        raw_p_values.append(p_value)
        print(f"{name}: statistic={statistic:.4f}, raw p-value={p_value:.4f}")

    # BH correction applied only within this model's own group of 3 - not jointly across all 9
    rejected, p_adjusted, _, _ = multipletests(raw_p_values, alpha=0.05, method="fdr_bh")

    model_results_df = pd.DataFrame({
        "model": model_name,
        "comparison": comparison_names,
        "wilcoxon_statistic": wilcoxon_statistics,
        "raw_p_value": raw_p_values,
        "p_value_fdr_adjusted": p_adjusted,
        "significant_at_05_fdr": rejected,
    })

    all_baseline_results.append(model_results_df)

baseline_results_df = pd.concat(all_baseline_results, ignore_index=True)
baseline_results_df = baseline_results_df.sort_values(["model", "raw_p_value"]).reset_index(drop=True)

print("\nBaseline comparison significance results (Benjamini-Hochberg corrected per model):")
print(baseline_results_df.to_string(index=False))

print("\nModel-vs-model comparison results (raw p-values, no correction):")
print(model_vs_model_df.to_string(index=False))

baseline_results_df.to_csv("baseline_comparison_significance_results_per_model.csv", index=False)
model_vs_model_df.to_csv("model_vs_model_significance_results.csv", index=False)