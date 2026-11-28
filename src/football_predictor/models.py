"""The three classifiers: how to build them, their search spaces and tuned settings."""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


def _logistic_regression(seed, **params):
    return LogisticRegression(solver="saga", tol=1e-3, max_iter=10_000,
                              class_weight="balanced", random_state=seed, **params)


def _random_forest(seed, **params):
    return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **params)


def _xgboost(seed, **params):
    # XGBoost has no class_weight option, so class balance comes from sample weights
    # (see ModelSpec.fit_params). n_jobs=1 by default because searches parallelise
    # across candidates. Note that with subsampling, XGBoost's results depend on
    # the number of threads, so n_jobs is part of a reproducible configuration.
    settings = dict(objective="multi:softprob", num_class=3, n_jobs=1, random_state=seed)
    settings.update(params)
    return XGBClassifier(**settings)


def _abs_coefficients(model):
    return np.abs(model.coef_).sum(axis=0)


def _tree_importances(model):
    return model.feature_importances_


@dataclass
class ModelSpec:
    name: str                     # used in result folder names
    display_name: str
    build: Callable               # build(seed, **params) -> unfitted estimator
    uses_team_names: bool
    search_space: dict
    # Settings chosen after tuning, per sentiment variant.
    tuned_params: dict
    # Model-based importance used to pick which group to drop in RFECV.
    importance: Callable
    importance_label: str
    sample_weights: bool = False  # balance classes with sample weights instead of class_weight
    scaler: object = None         # scaler for the analysis pipeline (None = no scaling)
    # Settings for the RFECV fits, per variant, where they differ from tuned_params.
    rfecv_params: dict = field(default_factory=dict)
    search_scalers: list = field(default_factory=list)

    def preprocessor(self, numeric_columns, team_columns=(), scaler=None):
        steps = [("numeric_stats", clone(scaler) if scaler is not None else "passthrough",
                  list(numeric_columns))]
        if team_columns:
            steps.append(("team_names",
                          OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                          list(team_columns)))
        return ColumnTransformer(steps)

    def pipeline(self, numeric_columns, team_columns=(), seed=42, params=None, scaler=None):
        return Pipeline([
            ("preprocessing", self.preprocessor(numeric_columns, team_columns, scaler)),
            ("model", self.build(seed, **(params or {}))),
        ])

    def fit_params(self, y):
        if not self.sample_weights:
            return {}
        return {"model__sample_weight": compute_sample_weight("balanced", y)}


_XGB_TUNED = dict(n_estimators=226, max_depth=3, subsample=0.5, colsample_bytree=0.9,
                  min_child_weight=7, gamma=0.1, reg_alpha=0.5, reg_lambda=1.0)

MODELS = {
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        display_name="Logistic Regression",
        build=_logistic_regression,
        uses_team_names=False,
        search_space={
            "model__C": loguniform(1e-3, 1e1),
            "model__l1_ratio": uniform(0, 1),
        },
        search_scalers=[StandardScaler(), RobustScaler()],
        scaler=RobustScaler(),
        tuned_params={v: dict(C=0.056605, l1_ratio=0.765096) for v in ("none", "vader", "llm")},
        importance=_abs_coefficients,
        importance_label="summed |coefficient|",
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        display_name="Random Forest",
        build=_random_forest,
        uses_team_names=True,
        search_space={
            "model__n_estimators": randint(100, 600),
            "model__max_depth": [3, 5, 7],
            "model__min_samples_split": randint(2, 20),
            "model__min_samples_leaf": randint(5, 15),
            "model__max_features": ["sqrt", "log2", 0.5, None],
            "model__min_impurity_decrease": [0.0, 0.0005, 0.001, 0.005],
            "model__bootstrap": [True],
            "model__criterion": ["gini", "entropy"],
            "model__max_samples": [0.5, 0.7, 0.9, None],
        },
        tuned_params={v: dict(n_estimators=279, max_depth=7, min_samples_split=10,
                              min_samples_leaf=12, max_features=0.5,
                              min_impurity_decrease=0.005, bootstrap=True,
                              max_samples=0.7, criterion="entropy")
                      for v in ("none", "vader", "llm")},
        importance=_tree_importances,
        importance_label="MDI importance",
    ),
    "xgboost": ModelSpec(
        name="xgboost",
        display_name="XGBoost",
        build=_xgboost,
        uses_team_names=True,
        search_space={
            "model__n_estimators": randint(100, 600),
            "model__max_depth": [3, 5, 7, 9],
            "model__learning_rate": uniform(0.01, 0.29),
            "model__subsample": [0.5, 0.7, 0.9, 1.0],
            "model__colsample_bytree": [0.5, 0.7, 0.9, 1.0],
            "model__min_child_weight": randint(1, 10),
            "model__gamma": [0, 0.1, 0.5, 1, 2],
            "model__reg_lambda": [0.5, 0.8, 0.9, 1, 1.5, 2],
            "model__reg_alpha": [0.5, 0.8, 0.9, 1, 1.5, 2],
        },
        # As run for the dissertation: the sentiment variants used the unrounded
        # learning rate and multi-threaded fits for the main model, while all RFECV
        # fits used the rounded rate (0.0174) single-threaded.
        tuned_params={
            "none": dict(_XGB_TUNED, learning_rate=0.0174),
            "vader": dict(_XGB_TUNED, learning_rate=0.017352, n_jobs=-1),
            "llm": dict(_XGB_TUNED, learning_rate=0.017352, n_jobs=-1),
        },
        rfecv_params={v: dict(_XGB_TUNED, learning_rate=0.0174) for v in ("vader", "llm")},
        importance=_tree_importances,
        importance_label="gain importance",
        sample_weights=True,
    ),
}
