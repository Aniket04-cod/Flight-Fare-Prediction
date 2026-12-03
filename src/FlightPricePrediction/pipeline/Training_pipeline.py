"""
Train, select and evaluate the fare model.

    python -m src.FlightPricePrediction.pipeline.Training_pipeline [--quick] [--no-mlflow]

Steps
  1. validate the dataset and hold out a test split (stratified by class)
  2. compare candidate models with K-fold CV on the training split only
  3. refit the winner on the full training split; score the test split once
  4. re-score the winner on a flight-grouped split (unseen flight numbers)
  5. fit 10th/90th percentile models for an 80% prediction interval
  6. score the original project's approach on the same test split
  7. save Artifacts/model_bundle.joblib, reports/benchmark.{md,json}, MLflow runs
"""

import argparse
import sys
import time
from contextlib import nullcontext

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

from src.FlightPricePrediction.components import Model_evaluation as evaluation
from src.FlightPricePrediction.components.Model_trainer import (
    candidate_models,
    cross_validate_candidates,
    quantile_models,
    select_best,
)
from src.FlightPricePrediction.config import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DATA_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from src.FlightPricePrediction.logger import logging
from src.FlightPricePrediction.schema import validate
from src.FlightPricePrediction.utils.utils import file_sha256, save_bundle


def original_baseline(n_estimators: int = 100) -> Pipeline:
    """The original project's approach: ordinal + MinMax, default RandomForest."""

    prep = ColumnTransformer([
        ("num", MinMaxScaler(), NUMERIC_FEATURES),
        ("cat", Pipeline([
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("scale", MinMaxScaler()),
        ]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prep", prep), ("model", RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1,
                                                                       random_state=RANDOM_STATE))])


def run(data_path=DATA_PATH, quick=False, use_mlflow=True, folds=3, sample=None, baseline=True) -> dict:
    started = time.time()
    data = validate(pd.read_csv(data_path))

    if sample:
        data = data.sample(n=min(sample, len(data)), random_state=RANDOM_STATE)

    train, test = train_test_split(data, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["class"])
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    print(f"Data: {len(data):,} rows -> train {len(train):,} / test {len(test):,}")
    print(f"Model selection: {folds}-fold CV on the training split")

    if use_mlflow:
        evaluation.start_tracking()
    run_context = mlflow.start_run(run_name="benchmark") if use_mlflow else nullcontext()

    with run_context:
        candidates = candidate_models(quick=quick)
        results = cross_validate_candidates(candidates, X_train, y_train, folds=folds)
        best = select_best(results)
        print(f"Selected: {best.name}")

        if use_mlflow:
            evaluation.log_candidates(results)

        model = candidates[best.name].fit(X_train, y_train)
        predictions = model.predict(X_test)

        report = {
            "generated_at": evaluation.now(),
            "data": {
                "path": str(data_path),
                "sha256": file_sha256(data_path),
                "rows": int(len(data)),
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
            },
            "protocol": {"selection": f"{folds}-fold CV on train, metric MAE", "quick": quick},
            "candidates": [
                {"name": r.name, "cv": r.cv, "fit_seconds": r.fit_seconds, "params": r.params} for r in results
            ],
            "selected_model": best.name,
            "test": evaluation.regression_metrics(y_test, predictions),
            "by_class": evaluation.segment_metrics(test, predictions, "class"),
            "by_airline": evaluation.segment_metrics(test, predictions, "airline"),
        }

        print("Scoring on unseen flight numbers (grouped split)...")
        report["unseen_flights"] = evaluation.grouped_holdout(candidates[best.name], data)

        print("Fitting prediction-interval models...")
        bounds = quantile_models(quick=quick)
        lower = bounds["lower"].fit(X_train, y_train)
        upper = bounds["upper"].fit(X_train, y_train)
        report["interval"] = evaluation.interval_coverage(y_test, lower.predict(X_test), upper.predict(X_test))

        if baseline:
            print("Scoring the original pipeline's approach on the same test split...")
            base = original_baseline(n_estimators=20 if quick else 100).fit(X_train, y_train)
            report["baseline"] = {"model": "RandomForestRegressor (original)",
                                  **evaluation.regression_metrics(y_test, base.predict(X_test))}

        report["duration_seconds"] = round(time.time() - started, 1)

        if use_mlflow:
            evaluation.log_final(report, model)

    bundle = {
        "model": model,
        "lower": lower,
        "upper": upper,
        "metadata": {
            "version": time.strftime("%Y%m%d-%H%M%S"),
            "selected_model": best.name,
            "features": FEATURES,
            "categories": CATEGORIES,
            "test_metrics": report["test"],
            "interval": report["interval"],
            "data_sha256": report["data"]["sha256"],
            "trained_rows": int(len(train)),
        },
    }
    path = save_bundle(bundle)

    evaluation.write_report(report)
    logging.info(f"Training finished: {best.name} test={report['test']}")

    print(f"\nTest MAE {report['test']['mae']:,.0f}  R2 {report['test']['r2']:.4f}  "
          f"| unseen-flight R2 {report['unseen_flights'].get('r2', float('nan')):.4f}  "
          f"| interval coverage {report['interval']['coverage']:.1%}")
    print(f"Saved {path} and reports/benchmark.md in {report['duration_seconds']}s")

    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(DATA_PATH), help="CSV in the Kaggle 'Clean_Dataset' format")
    parser.add_argument("--quick", action="store_true", help="smaller models, for a fast check")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--sample", type=int, help="train on a random sample of N rows")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--no-baseline", action="store_true", help="skip re-scoring the original approach")
    args = parser.parse_args(argv)

    run(args.data, quick=args.quick, use_mlflow=not args.no_mlflow, folds=args.folds,
        sample=args.sample, baseline=not args.no_baseline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
