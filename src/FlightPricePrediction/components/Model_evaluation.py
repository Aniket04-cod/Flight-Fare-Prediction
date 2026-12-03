"""
Final evaluation, experiment tracking and the benchmark report.

Two test views of the chosen model:

* random holdout - the usual 80/20 split (comparable with the original
  project's numbers);
* unseen flights - a split grouped by flight number, so every flight code
  in the test set is absent from training. The Kaggle data has many rows
  per flight (one per booking lead time), so a random split lets a model
  partly memorise a flight's price level. The grouped score is the more
  honest estimate for a schedule the model has not seen.
"""

import json
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from src.FlightPricePrediction.config import (
    FEATURES,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    TEST_SIZE,
)
from src.FlightPricePrediction.logger import logging


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def segment_metrics(frame: pd.DataFrame, y_pred, column: str) -> dict:
    out = {}

    for value, part in frame.assign(_pred=np.asarray(y_pred)).groupby(column):
        out[str(value)] = {**regression_metrics(part[TARGET], part["_pred"]), "rows": int(len(part))}

    return out


def interval_coverage(y_true, lower, upper) -> dict:
    y_true = np.asarray(y_true)
    inside = (y_true >= lower) & (y_true <= upper)

    return {
        "coverage": float(inside.mean()),
        "mean_width": float(np.mean(np.asarray(upper) - np.asarray(lower))),
    }


def grouped_holdout(model, data: pd.DataFrame) -> dict:
    """Refit on a flight-grouped split and score on unseen flight numbers."""

    if "flight" not in data.columns:
        return {}

    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(data, groups=data["flight"]))
    train, test = data.iloc[train_idx], data.iloc[test_idx]

    fitted = clone(model).fit(train[FEATURES], train[TARGET])

    return {
        **regression_metrics(test[TARGET], fitted.predict(test[FEATURES])),
        "test_rows": int(len(test)),
        "test_flights": int(test["flight"].nunique()),
        "overlapping_flights": int(len(set(train["flight"]) & set(test["flight"]))),
    }


# =========================
# MLflow
# =========================


def start_tracking():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def log_candidates(results) -> None:
    for result in results:
        with mlflow.start_run(run_name=result.name, nested=True):
            mlflow.log_params(result.params)
            for metric, values in result.cv.items():
                mlflow.log_metric(f"cv_{metric}", values["mean"])
                mlflow.log_metric(f"cv_{metric}_std", values["std"])
            mlflow.log_metric("cv_seconds", result.fit_seconds)


def log_final(report: dict, model) -> None:
    mlflow.log_param("selected_model", report["selected_model"])
    for name, value in report["test"].items():
        mlflow.log_metric(f"test_{name}", value)
    for name, value in report.get("unseen_flights", {}).items():
        if isinstance(value, float):
            mlflow.log_metric(f"unseen_flight_{name}", value)
    if report.get("interval"):
        mlflow.log_metric("interval_coverage", report["interval"]["coverage"])

    mlflow.sklearn.log_model(
        model,
        name="model",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )
    mlflow.log_dict(report, "benchmark.json")


# =========================
# Report
# =========================


def write_report(report: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS_DIR / "benchmark.md").write_text(render_markdown(report), encoding="utf-8")
    logging.info(f"Benchmark report written to {REPORTS_DIR}")


def _rupees(value: float) -> str:
    return f"₹{value:,.0f}"


def render_markdown(report: dict) -> str:
    lines = [
        "# Model benchmark",
        "",
        f"Generated {report['generated_at']} on {report['data']['rows']:,} rows "
        f"(train {report['data']['train_rows']:,} / test {report['data']['test_rows']:,}, "
        f"data sha256 `{report['data']['sha256'][:12]}`).",
        "",
        "## Model selection (3-fold CV on the training split only)",
        "",
        "| Model | CV MAE | CV RMSE | CV R² | Time |",
        "|---|---|---|---|---|",
    ]

    for c in sorted(report["candidates"], key=lambda c: c["cv"]["mae"]["mean"]):
        marker = " **(selected)**" if c["name"] == report["selected_model"] else ""
        lines.append(
            f"| {c['name']}{marker} | {_rupees(c['cv']['mae']['mean'])} ± {c['cv']['mae']['std']:,.0f} | "
            f"{_rupees(c['cv']['rmse']['mean'])} | {c['cv']['r2']['mean']:.4f} | {c['fit_seconds']:.0f}s |"
        )

    t = report["test"]
    lines += [
        "",
        f"## Held-out test set ({report['selected_model']}, scored once)",
        "",
        "| Metric | Random 80/20 holdout | Unseen flight numbers |",
        "|---|---|---|",
    ]

    u = report.get("unseen_flights") or {}

    def cell(source, key, fmt):
        return fmt(source[key]) if key in source else "-"

    for key, label, fmt in [
        ("mae", "MAE", _rupees),
        ("rmse", "RMSE", _rupees),
        ("mape", "MAPE", lambda v: f"{v:.1%}"),
        ("r2", "R²", lambda v: f"{v:.4f}"),
    ]:
        lines.append(f"| {label} | {cell(t, key, fmt)} | {cell(u, key, fmt)} |")

    if u:
        lines += ["", f"The grouped split holds out {u['test_flights']:,} flight numbers "
                      f"({u['test_rows']:,} rows) that never appear in training."]

    lines += ["", "## Error by cabin class (random holdout)", "", "| Class | Rows | MAE | MAPE |", "|---|---|---|---|"]
    for name, m in report["by_class"].items():
        lines.append(f"| {name} | {m['rows']:,} | {_rupees(m['mae'])} | {m['mape']:.1%} |")

    if report.get("interval"):
        i = report["interval"]
        lines += [
            "",
            "## Prediction interval",
            "",
            f"LightGBM quantile models (10th/90th percentile) give each prediction an 80% range. "
            f"On the test set, **{i['coverage']:.1%}** of true fares fall inside it "
            f"(target 80%), with a mean width of {_rupees(i['mean_width'])}.",
        ]

    if report.get("baseline"):
        b = report["baseline"]
        lines += [
            "",
            "## Versus the original pipeline (same test split)",
            "",
            "| | Original approach | This pipeline |",
            "|---|---|---|",
            f"| Model | {b['model']} | {report['selected_model']} |",
            "| How it was chosen | best R² **on the test set** | 3-fold CV on train only |",
            f"| MAE | {_rupees(b['mae'])} | {_rupees(t['mae'])} |",
            f"| RMSE | {_rupees(b['rmse'])} | {_rupees(t['rmse'])} |",
            f"| MAPE | {b['mape']:.1%} | {t['mape']:.1%} |",
            f"| R² | {b['r2']:.4f} | {t['r2']:.4f} |",
            "| Prediction range | no | 80% interval |",
            "| Unseen categories | raises an error | handled |",
        ]

    return "\n".join(lines) + "\n"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
