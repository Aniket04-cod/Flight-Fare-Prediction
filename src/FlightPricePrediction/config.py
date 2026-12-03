"""
Paths and settings in one place, read from the environment with sensible
defaults. Everything uses pathlib, so the project runs the same on Linux,
macOS and Windows (the original code hard-coded a Windows path).
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(os.getenv("FLIGHT_DATA_PATH", PROJECT_ROOT / "Notebook_Experiments" / "Data" / "data.csv"))
ARTIFACTS_DIR = Path(os.getenv("FLIGHT_ARTIFACTS_DIR", PROJECT_ROOT / "Artifacts"))
REPORTS_DIR = Path(os.getenv("FLIGHT_REPORTS_DIR", PROJECT_ROOT / "reports"))
LOG_DIR = Path(os.getenv("FLIGHT_LOG_DIR", PROJECT_ROOT / "logs"))

# A local SQLite store by default (MLflow 3 retired the ./mlruns file store).
# Point this at your own server or DagsHub repo to track remotely.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "flight-fare-prediction")

RANDOM_STATE = int(os.getenv("FLIGHT_RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("FLIGHT_TEST_SIZE", "0.2"))

TARGET = "price"

CATEGORICAL_FEATURES = [
    "airline",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
]
NUMERIC_FEATURES = ["duration", "days_left"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Present in the raw Kaggle file but not model inputs: a row index and the
# flight number (kept only to build the grouped "unseen flight" split).
ID_COLUMNS = ["Unnamed: 0", "flight"]

# The known category levels. Used for API validation and the HTML form.
CATEGORIES = {
    "airline": ["AirAsia", "Air_India", "GO_FIRST", "Indigo", "SpiceJet", "Vistara"],
    "source_city": ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"],
    "destination_city": ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"],
    "departure_time": ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"],
    "arrival_time": ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"],
    "stops": ["zero", "one", "two_or_more"],
    "class": ["Economy", "Business"],
}
