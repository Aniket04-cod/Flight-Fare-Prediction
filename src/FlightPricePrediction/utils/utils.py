import hashlib
import os
import pickle
import sys

import joblib

from src.FlightPricePrediction.config import ARTIFACTS_DIR
from src.FlightPricePrediction.exception import customexception
from src.FlightPricePrediction.logger import logging

BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"


def save_object(file_path, obj):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        raise customexception(e, sys) from e


def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        logging.info("Exception Occured in load_object function utils")
        raise customexception(e, sys) from e


def save_bundle(bundle: dict, path=BUNDLE_PATH):
    """Model + interval models + metadata in one versioned file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path=BUNDLE_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model at {path}. Run: python -m src.FlightPricePrediction.pipeline.Training_pipeline"
        )
    return joblib.load(path)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
