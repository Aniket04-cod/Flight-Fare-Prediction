"""A small dataset in the Kaggle schema with a known pricing rule."""

import numpy as np
import pandas as pd

from src.FlightPricePrediction.config import CATEGORIES

AIRLINE_FACTOR = {"AirAsia": 0.8, "Air_India": 1.1, "GO_FIRST": 0.85, "Indigo": 0.9, "SpiceJet": 0.85, "Vistara": 1.2}
STOPS_FACTOR = {"zero": 0.9, "one": 1.0, "two_or_more": 1.1}


def make_dataset(rows: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pick = {name: rng.choice(values, rows) for name, values in CATEGORIES.items()}

    same = pick["source_city"] == pick["destination_city"]
    pick["destination_city"][same] = np.where(pick["source_city"][same] == "Delhi", "Mumbai", "Delhi")

    duration = rng.uniform(1, 30, rows).round(2)
    days_left = rng.integers(1, 50, rows)
    base = np.where(pick["class"] == "Business", 45000, 5000)
    price = (
        base
        * np.vectorize(AIRLINE_FACTOR.get)(pick["airline"])
        * np.vectorize(STOPS_FACTOR.get)(pick["stops"])
        * (1 + (50 - days_left) / 60)
        * (1 + duration / 40)
        * rng.normal(1, 0.05, rows)
    ).round()

    return pd.DataFrame({
        "Unnamed: 0": np.arange(rows),
        "airline": pick["airline"],
        "flight": [f"XX-{n}" for n in rng.integers(100, 400, rows)],
        "source_city": pick["source_city"],
        "departure_time": pick["departure_time"],
        "stops": pick["stops"],
        "arrival_time": pick["arrival_time"],
        "destination_city": pick["destination_city"],
        "class": pick["class"],
        "duration": duration,
        "days_left": days_left,
        "price": price,
    })
