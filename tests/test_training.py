import json

import numpy as np
from sklearn.pipeline import Pipeline

from src.FlightPricePrediction.components.Data_transformation import build_preprocessor
from src.FlightPricePrediction.components.Model_evaluation import interval_coverage, regression_metrics
from src.FlightPricePrediction.components.Model_trainer import CandidateResult, candidate_models, select_best
from tests.synthetic import make_dataset


def test_every_candidate_is_a_full_pipeline():
    for name, model in candidate_models(quick=True).items():
        assert isinstance(model, Pipeline), name
        assert "prep" in model.named_steps


def test_preprocessors_accept_unseen_categories():
    train = make_dataset(200)
    unseen = train.head(1).copy()
    unseen["airline"] = "NewAir"

    for kind in ("onehot", "ordinal"):
        prep = build_preprocessor(kind).fit(train)
        assert prep.transform(unseen).shape[0] == 1


def test_selection_uses_cv_mae_not_test_scores():
    results = [
        CandidateResult("a", {"mae": {"mean": 900.0}, "r2": {"mean": 0.99}}, 1.0),
        CandidateResult("b", {"mae": {"mean": 800.0}, "r2": {"mean": 0.98}}, 1.0),
    ]

    assert select_best(results).name == "b"


def test_metrics_and_coverage():
    m = regression_metrics([100, 200], [110, 190])
    assert m["mae"] == 10 and round(m["mape"], 3) == 0.075

    cov = interval_coverage(np.array([5, 15]), np.array([0, 0]), np.array([10, 10]))
    assert cov == {"coverage": 0.5, "mean_width": 10.0}


def test_training_run_reports_and_saves_everything(trained, tmp_root):
    report = trained

    assert report["selected_model"] in candidate_models(quick=True)
    assert report["test"]["r2"] > 0.8                       # synthetic rule is learnable
    assert set(report["by_class"]) == {"Business", "Economy"}
    assert report["unseen_flights"]["overlapping_flights"] == 0
    assert 0.5 < report["interval"]["coverage"] <= 1.0
    assert "baseline" in report

    saved = json.loads((tmp_root / "reports" / "benchmark.json").read_text())
    assert saved["selected_model"] == report["selected_model"]
    assert "Held-out test set" in (tmp_root / "reports" / "benchmark.md").read_text()
    assert (tmp_root / "Artifacts" / "model_bundle.joblib").exists()


def test_training_logs_to_mlflow(trained, tmp_root):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(tmp_root / 'mlflow.db').as_posix()}")
    runs = mlflow.search_runs(experiment_names=["flight-fare-prediction"])

    assert len(runs) >= 6        # parent benchmark run + one nested run per candidate
    assert "metrics.test_mae" in runs.columns
