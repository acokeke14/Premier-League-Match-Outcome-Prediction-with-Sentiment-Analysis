
# sentiment comparison script

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight

from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests
from itertools import combinations
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
#---------------------------------------------------------------------------------------------------------
# RPS per-match function

def rps_per_match(y_true, y_proba, classes_order):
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

classes_order = ['A', 'D', 'H']
classes_order_encoded = [0, 1, 2]

#---------------------------------------------------------------------------------------------------------

# initial data preprocessing. Reads in data and sorts chronologically
dataset = "Fotmob_Dataset/model_input_full_features_with_pi_ratings.csv"
match_data = pd.read_csv(dataset, encoding="utf-8-sig", na_values=["N/A"])

match_data["date"] = pd.to_datetime(match_data["date"], format="%Y-%m-%d")
match_data = match_data.sort_values("date").reset_index(drop=True)

classifier_output_column = "full_time_result"
team_name_columns = ["home_team", "away_team"]

# columns that are to be excluded from ALL models i.e. identification columns and data leakage threats
base_excluded_columns = [
    "home_score", "away_score", "full_time_result", "season", "match_id", "date",
    "is_matchweek1",
]


# dict holding all of the columns that are to be excluded for each model type: base, VADER, LLM
sentiment_variants = {
    "base":  base_excluded_columns + ["home_sentiment_vader", "away_sentiment_vader",
                                        "home_sentiment_llm", "away_sentiment_llm"],
    "vader": base_excluded_columns + ["home_sentiment_llm", "away_sentiment_llm"],
    "llm":   base_excluded_columns + ["home_sentiment_vader", "away_sentiment_vader"],
}

LR_sentiment_variants = {
    "base":  base_excluded_columns + ["home_sentiment_vader", "away_sentiment_vader",
                                        "home_sentiment_llm", "away_sentiment_llm", "home_team", "away_team"],
    "vader": base_excluded_columns + ["home_sentiment_llm", "away_sentiment_llm", "home_team", "away_team"],
    "llm":   base_excluded_columns + ["home_sentiment_vader", "away_sentiment_vader", "home_team", "away_team"],


}

# stores all numeric columns into a list
all_numeric_cols_across_variants = [
    c for c in match_data.columns
    if c not in base_excluded_columns and c not in team_name_columns
]

# removes rows with missing data as per usual
initial_rows = len(match_data)
match_data = match_data.dropna(subset=list(all_numeric_cols_across_variants)).reset_index(drop=True)
rows_removed = initial_rows - len(match_data)
print(f"Removed {rows_removed} matches with incomplete rolling-average history. "
      f"{len(match_data)} matches remain.")


# defines train/test separation point and defines the relevant columns from the feature set
separation_point = int(len(match_data) * 0.8)
match_results = match_data[classifier_output_column].copy()

classifier_training_answers = match_results[:separation_point]
classifier_test_answers = match_results[separation_point:]

# label-encoded versions - for XGBoost only
label_encoder = LabelEncoder()
label_encoder.fit(classifier_training_answers)
classifier_training_answers_encoded = label_encoder.transform(classifier_training_answers)
classifier_test_answers_encoded = label_encoder.transform(classifier_test_answers)
print("Label encoder classes:", label_encoder.classes_)

# Final hyperparameter configurations for both models
RF_FINAL_CONFIG = dict(
    n_estimators=279, max_depth=7, min_samples_split=10, min_samples_leaf=12,
    max_features=0.5, min_impurity_decrease=0.005, bootstrap=True, max_samples=0.7,
    criterion='entropy', class_weight="balanced", random_state=42, n_jobs=-1,
)

XGB_FINAL_CONFIG = dict(
    n_estimators=226, max_depth=3, learning_rate=0.017352, subsample=0.5,
    colsample_bytree=0.9, min_child_weight=7, gamma=0.1, reg_alpha=0.5, reg_lambda=1.0,
    objective="multi:softprob", num_class=3, random_state=42, n_jobs=1,
)

LR_FINAL_CONFIG = dict(
        C=0.056605,
        l1_ratio=0.765096,
        solver="saga",
        tol=1e-3,
        max_iter=10000,
        class_weight="balanced",
        random_state=42,
    )

#---------------------------------------------------------------------------------------------------------
# fit RF and XGBoost for each of the three sentiment variants

# these are shared across every variant/model
xgb_sample_weights = compute_sample_weight(class_weight="balanced", y=classifier_training_answers_encoded)

rf_proba = {}    # variant name -> test-set predict_proba array
xgb_proba = {}
LR_proba = {}

# loops through the excluded columns for each model type, creates a feature set that excludes said excluded
# columns, and then creates and fits an XGB model and a RF model
for variant_name, excluded_columns in sentiment_variants.items():

    # builds this variant's own feature set from the shared match_data
    feature_columns = [c for c in match_data.columns if c not in excluded_columns]
    numeric_stat_columns = [c for c in feature_columns if c not in team_name_columns]

    feature_data = match_data[feature_columns].copy()
    training_input = feature_data[:separation_point]
    test_input = feature_data[separation_point:]

    # fresh preprocessing step per variant, since numeric_stat_columns differs (VADER/LLM
    # variants include 2 extra sentiment columns that base doesn't have)
    preprocessing = ColumnTransformer(transformers=[
        ("numeric_stats", "passthrough", numeric_stat_columns),
        ("team_names", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), team_name_columns),
    ])

    #-------------------------------------------------------------------------------------------------
    # Random Forest for this variant (again, variant is base/vader/llm)

    rf_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", RandomForestClassifier(**RF_FINAL_CONFIG)),
    ])

    # trains the model to the training data
    rf_pipeline.fit(training_input, classifier_training_answers)
    # stores the RF variant probability distribution into the RF_proba dict under the key 'variant_name'
    rf_proba[variant_name] = rf_pipeline.predict_proba(test_input)

    print(f"RF [{variant_name}] classes_ order:", rf_pipeline.named_steps["model"].classes_)

    #-------------------------------------------------------------------------------------------------
    # XGBoost for this variant - needs its own fresh preprocessing instance too, since sklearn
    # Pipelines shouldn't have their fitted transformers reused across separate .fit() calls

    xgb_preprocessing = ColumnTransformer(transformers=[
        ("numeric_stats", "passthrough", numeric_stat_columns),
        ("team_names", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), team_name_columns),
    ])

    xgb_pipeline = Pipeline(steps=[
        ("preprocessing", xgb_preprocessing),
        ("model", XGBClassifier(**XGB_FINAL_CONFIG)),
    ])
    xgb_pipeline.fit(
        training_input, classifier_training_answers_encoded,
        model__sample_weight=xgb_sample_weights,
    )
    xgb_proba[variant_name] = xgb_pipeline.predict_proba(test_input)

    print(f"Fitted variant: {variant_name} (RF and XGBoost both complete)\n")

for LR_variant_name, LR_excluded_columns in LR_sentiment_variants.items():

    # builds this variant's own feature set from the shared match_data
    LR_feature_columns = [c for c in match_data.columns if c not in LR_excluded_columns]
    LR_numeric_stat_columns = [c for c in LR_feature_columns if c not in team_name_columns]

    LR_feature_data = match_data[LR_feature_columns].copy()
    LR_training_input = LR_feature_data[:separation_point]
    LR_test_input = LR_feature_data[separation_point:]

    # fresh preprocessing step per variant, since numeric_stat_columns differs (VADER/LLM
    # variants include 2 extra sentiment columns that base doesn't have)
    LR_preprocessing = RobustScaler()

    #-------------------------------------------------------------------------------------------------
    # Logistic Regressor for this variant (again, variant is base/vader/llm)

    LR_pipeline = Pipeline(steps=[
        ("preprocessing", LR_preprocessing),
        ("model", LogisticRegression(**LR_FINAL_CONFIG)),
    ])

    # trains the model to the training data
    LR_pipeline.fit(LR_training_input, classifier_training_answers)
    # stores the RF variant probability distribution into the RF_proba dict under the key 'variant_name'
    LR_proba[LR_variant_name] = LR_pipeline.predict_proba(LR_test_input)

    print(f"LR [{LR_variant_name}] classes_ order:", LR_pipeline.named_steps["model"].classes_)


    print(f"Fitted variant: {LR_variant_name} (LR complete)\n")


print("rf_proba keys:", list(rf_proba.keys()))
print("xgb_proba keys:", list(xgb_proba.keys()))
print("LR_proba keys:", list(LR_proba.keys()))

#---------------------------------------------------------------------------------------------------------
# Step 3: calculates per-match RPS for every variant and stores it in the associated model based dict with
# a key that is the variant name,as defined previous

rf_per_match = {
    variant: rps_per_match(classifier_test_answers.tolist(), proba, classes_order=classes_order)
    for variant, proba in rf_proba.items()
}

xgb_per_match = {
    variant: rps_per_match(classifier_test_answers_encoded.tolist(), proba, classes_order=classes_order_encoded)
    for variant, proba in xgb_proba.items()
}

# creates a dictionary of RPS per match with keys being the names of each model variant
LR_per_match = {
    variant: rps_per_match(classifier_test_answers.tolist(), proba, classes_order=classes_order)
    for variant, proba in LR_proba.items()
}

# cross-check - mean of these RPS values in the per match dict should match the one produced from the RPS
# score in other scripts.
for model_name, per_match_dict in [("RF", rf_per_match), ("XGBoost", xgb_per_match), ("LR", LR_per_match)]:
    for variant, values in per_match_dict.items():
        print(f"{model_name} [{variant}] mean RPS: {values.mean():.4f}")

#---------------------------------------------------------------------------------------------------------

# function that conducts the significance testing for the models created above.
def run_sentiment_significance_pipeline(per_match_dict, model_name):
    '''
    :param per_match_dict: dict of {"base": array, "vader": array, "llm": array} - per-match
    RPS values for one model across its three sentiment variants
    :param model_name: used only for labelling printed output and the returned results
    :return: pandas DataFrame of the pairwise Wilcoxon/BH results, or None if Friedman found
    no significant difference (in which case no pairwise tests are run at all)
    '''

    # separates the per match RPS into its own variables
    base, vader, llm = per_match_dict["base"], per_match_dict["vader"], per_match_dict["llm"]

    # single omnibus test: is there ANY difference among the three variants at all?
    friedman_statistic, friedman_p = friedmanchisquare(base, vader, llm)
    print(f"\n{model_name} Friedman test: statistic={friedman_statistic:.4f}, p-value={friedman_p:.4f}")

    # if friedman test returns not significant (p>= 0.05), print the below. Otherwise the above occurs
    if friedman_p >= 0.05:
        print(f"{model_name}: Friedman test not significant - no pairwise tests conducted, "
              f"no evidence any sentiment variant differs from the others.")
        return None

    print(f"{model_name}: Friedman test significant - proceeding to pairwise Wilcoxon tests.")

    # all three pairwise comparisons, run unconditionally now that Friedman has justified doing so
    pairs = [("base", "vader"), ("base", "llm"), ("vader", "llm")]
    comparison_names = []
    wilcoxon_statistics = []
    raw_p_values = []

#   calculates the raw p values and wilcoxon t-statistic for each comparison pair and stores them
    #   appropriately
    for a, b in pairs:
        statistic, p_value = wilcoxon(per_match_dict[a], per_match_dict[b])
        comparison_names.append(f"{model_name}: {a} vs {b}")
        wilcoxon_statistics.append(statistic)
        raw_p_values.append(p_value)
        print(f"  {a} vs {b}: statistic={statistic:.4f}, raw p-value={p_value:.4f}")

    # Benjamini-Hochberg applied jointly across these 3 p-values -
    rejected, p_adjusted, _, _ = multipletests(raw_p_values, alpha=0.05, method="fdr_bh")

    # stores the above results in a pandas dataframe
    results_df = pd.DataFrame({
        "comparison": comparison_names,
        "wilcoxon_statistic": wilcoxon_statistics,
        "raw_p_value": raw_p_values,
        "p_value_fdr_adjusted": p_adjusted,
        "significant_at_05_fdr": rejected,
    })
    return results_df.sort_values("raw_p_value").reset_index(drop=True)

#---------------------------------------------------------------------------------------------------------
rf_sentiment_results = run_sentiment_significance_pipeline(rf_per_match, "RF")
xgb_sentiment_results = run_sentiment_significance_pipeline(xgb_per_match, "XGBoost")
LR_sentiment_results = run_sentiment_significance_pipeline(LR_per_match, "LogisticRegression")

print("\nRF sentiment comparison results:")
print(rf_sentiment_results if rf_sentiment_results is not None else "No significant difference found (Friedman).")

print("\nXGBoost sentiment comparison results:")
print(xgb_sentiment_results if xgb_sentiment_results is not None else "No significant difference found (Friedman).")

print("\nLogisticRegression sentiment comparison results:")
print(LR_sentiment_results if LR_sentiment_results is not None else "No significant difference found ("
                                                                    "Friedman).")



# saving results - only writes a CSV for a model if Friedman actually found something worth
# reporting pairwise; otherwise there's nothing meaningful to save for that model
if rf_sentiment_results is not None:
    rf_sentiment_results.to_csv("rf_sentiment_significance_results.csv", index=False)
if xgb_sentiment_results is not None:
    xgb_sentiment_results.to_csv("xgb_sentiment_significance_results.csv", index=False)
if LR_sentiment_results is not None:
    LR_sentiment_results.to_csv("LR_sentiment_significance_results.csv", index=False)







































