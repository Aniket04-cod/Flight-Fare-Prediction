"""Load the trained bundle once and predict fares with an 80% range."""

import sys
import threading

import numpy as np
import pandas as pd

from src.FlightPricePrediction.config import FEATURES
from src.FlightPricePrediction.exception import customexception
from src.FlightPricePrediction.logger import logging
from src.FlightPricePrediction.utils.utils import BUNDLE_PATH, load_bundle


class PredictPipeline:
    """
    The original loaded two pickles from disk on every request. The bundle
    (model + interval models + metadata) is now loaded once per process.
    """

    _bundle = None
    _lock = threading.Lock()

    def __init__(self, bundle_path=BUNDLE_PATH):
        self.bundle_path = bundle_path

    @property
    def bundle(self) -> dict:
        if PredictPipeline._bundle is None:
            with PredictPipeline._lock:
                if PredictPipeline._bundle is None:
                    PredictPipeline._bundle = load_bundle(self.bundle_path)
        return PredictPipeline._bundle

    @classmethod
    def reset(cls):
        cls._bundle = None

    @property
    def metadata(self) -> dict:
        return self.bundle["metadata"]

    def predict(self, features: pd.DataFrame):
        """Point predictions only (kept for backwards compatibility)."""

        return self.predict_with_range(features)["price"].to_numpy()

    def predict_with_range(self, features: pd.DataFrame) -> pd.DataFrame:
        try:
            frame = features.rename(columns={"classs": "class"})[FEATURES]
            bundle = self.bundle

            price = bundle["model"].predict(frame)
            lower = bundle["lower"].predict(frame)
            upper = bundle["upper"].predict(frame)

            # Independent quantile models can cross; keep the range ordered
            # and always containing the point prediction.
            low = np.minimum.reduce([lower, upper, price])
            high = np.maximum.reduce([lower, upper, price])

            return pd.DataFrame({"price": price, "low": low, "high": high}, index=features.index)

        except FileNotFoundError:
            raise
        except Exception as e:
            logging.info("Exception occurred in prediction pipeline")
            raise customexception(e, sys) from e


class CustomData:
    def __init__(self, airline: str, source_city: str, departure_time: str, stops: str, arrival_time: str,
                 destination_city: str, classs: str, duration: float, days_left: int):
        self.airline = airline
        self.source_city = source_city
        self.departure_time = departure_time
        self.stops = stops
        self.arrival_time = arrival_time
        self.destination_city = destination_city
        self.classs = classs
        self.duration = duration
        self.days_left = days_left

    def get_data_as_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "airline": self.airline,
            "source_city": self.source_city,
            "departure_time": self.departure_time,
            "stops": self.stops,
            "arrival_time": self.arrival_time,
            "destination_city": self.destination_city,
            "class": self.classs,
            "duration": self.duration,
            "days_left": self.days_left,
        }])
