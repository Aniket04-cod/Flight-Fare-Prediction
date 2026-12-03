"""
Candidate models and leakage-free model selection.

The original trainer fitted every model on the training split, picked the
one with the best R2 *on the test split*, and then reported that same test
score - the test set was used for model selection, so the reported number
was optimistically biased. Here selection uses K-fold cross-validation on
the training split only; the test split is scored once, at the end.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.FlightPricePrediction.components.Data_transformation import build_preprocessor
from src.FlightPricePrediction.config import RANDOM_STATE
from src.FlightPricePrediction.logger import logging

SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

# Lower is better; MAE is in rupees, so it is what a user actually feels.
SELECTION_METRIC = "mae"


def log_target(regressor):
    """Fit on log(price): fares are right-skewed (Economy vs Business)."""

    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def candidate_models(quick: bool = False) -> dict[str, Pipeline]:
    # quick: a few seconds on a laptop - for tests and smoke checks only.
    trees = 30 if quick else 300

    return {
        "ridge_onehot": Pipeline([
            ("prep", build_preprocessor("onehot")),
            ("model", log_target(Ridge(alpha=1.0))),
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor("ordinal")),
            ("model", RandomForestRegressor(
                n_estimators=20 if quick else 120, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("prep", build_preprocessor("ordinal")),
            ("model", log_target(HistGradientBoostingRegressor(
                max_iter=trees * 2, learning_rate=0.1, max_leaf_nodes=63,
                categorical_features=list(range(7)), random_state=RANDOM_STATE,
            ))),
        ]),
        "xgboost": Pipeline([
            ("prep", build_preprocessor("ordinal")),
            ("model", log_target(XGBRegressor(
                n_estimators=trees * 2, learning_rate=0.08, max_depth=10, subsample=0.9,
                colsample_bytree=0.9, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
            ))),
        ]),
        "lightgbm": Pipeline([
            ("prep", build_preprocessor("ordinal")),
            ("model", log_target(LGBMRegressor(
                n_estimators=trees * 3, learning_rate=0.06, num_leaves=127, subsample=0.9,
                subsample_freq=1, colsample_bytree=0.9, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
            ))),
        ]),
    }


def quantile_models(quick: bool = False, lower: float = 0.1, upper: float = 0.9) -> dict[str, Pipeline]:
    """
    Two extra models for an 80% prediction interval. Quantile loss on
    log(price) is valid because quantiles commute with monotone transforms.
    """

    def model(alpha):
        return Pipeline([
            ("prep", build_preprocessor("ordinal")),
            ("model", log_target(LGBMRegressor(
                objective="quantile", alpha=alpha, n_estimators=60 if quick else 600, learning_rate=0.06,
                num_leaves=63, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
            ))),
        ])

    return {"lower": model(lower), "upper": model(upper)}


@dataclass
class CandidateResult:
    name: str
    cv: dict
    fit_seconds: float
    params: dict = field(default_factory=dict)


def cross_validate_candidates(models: dict[str, Pipeline], X, y, folds: int = 3) -> list[CandidateResult]:
    splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for name, pipeline in models.items():
        started = time.time()
        scores = cross_validate(pipeline, X, y, cv=splitter, scoring=SCORING, n_jobs=1)

        cv = {
            metric: {
                "mean": float(-scores[f"test_{metric}"].mean() if metric != "r2" else scores[f"test_{metric}"].mean()),
                "std": float(scores[f"test_{metric}"].std()),
            }
            for metric in SCORING
        }

        seconds = time.time() - started
        logging.info(f"CV {name}: {cv} in {seconds:.1f}s")
        print(f"  {name:<24} CV MAE {cv['mae']['mean']:>8.0f}  RMSE {cv['rmse']['mean']:>8.0f}  "
              f"R2 {cv['r2']['mean']:.4f}  ({seconds:.0f}s)")

        results.append(CandidateResult(name=name, cv=cv, fit_seconds=seconds,
                                       params=_flat_params(pipeline.named_steps["model"])))

    return results


def select_best(results: list[CandidateResult]) -> CandidateResult:
    return min(results, key=lambda r: r.cv[SELECTION_METRIC]["mean"])


def _flat_params(estimator) -> dict:
    inner = getattr(estimator, "regressor", estimator)
    params = {k: v for k, v in inner.get_params(deep=False).items() if isinstance(v, (int, float, str, bool))}
    params["log_target"] = isinstance(estimator, TransformedTargetRegressor)
    params["estimator"] = type(inner).__name__
    return params
