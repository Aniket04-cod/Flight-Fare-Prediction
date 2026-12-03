"""
Point every path at a temporary directory *before* the package is imported,
then train one quick model on synthetic data for the whole session.
"""

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="flightfare-tests-"))
os.environ["FLIGHT_ARTIFACTS_DIR"] = str(_TMP / "Artifacts")
os.environ["FLIGHT_REPORTS_DIR"] = str(_TMP / "reports")
os.environ["FLIGHT_LOG_DIR"] = str(_TMP / "logs")
os.environ["FLIGHT_DATA_PATH"] = str(_TMP / "data.csv")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(_TMP / 'mlflow.db').as_posix()}"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# No outbound telemetry from test runs (CI and sandboxes block it anyway,
# and a blocked call slows every MLflow import).
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import pytest  # noqa: E402

from tests.synthetic import make_dataset  # noqa: E402


@pytest.fixture(scope="session")
def data_path():
    path = Path(os.environ["FLIGHT_DATA_PATH"])
    make_dataset(3000).to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained(data_path):
    from src.FlightPricePrediction.pipeline.Prediction_pipeline import PredictPipeline
    from src.FlightPricePrediction.pipeline.Training_pipeline import run

    report = run(data_path, quick=True, use_mlflow=True, folds=2)
    PredictPipeline.reset()
    return report


@pytest.fixture(scope="session")
def tmp_root():
    return _TMP
