"""Validation of the raw dataset before anything is trained on it."""

import pandas as pd

from src.FlightPricePrediction.config import FEATURES, TARGET


class DataValidationError(ValueError):
    pass


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    The Kaggle file names the cabin column 'class'. Older versions of this
    project renamed it 'classs' (since `class` is a Python keyword) in some
    places but not others, so training failed with a KeyError. Accept both
    and settle on 'class'.
    """

    if "classs" in df.columns and "class" not in df.columns:
        df = df.rename(columns={"classs": "class"})

    return df


def validate(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    df = normalise_columns(df)

    required = FEATURES + ([TARGET] if require_target else [])
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise DataValidationError(f"Dataset is missing columns: {', '.join(missing)}")

    if df.empty:
        raise DataValidationError("Dataset is empty")

    problems = []

    if df[required].isna().any().any():
        problems.append("contains missing values in model columns")

    if (df["duration"] <= 0).any():
        problems.append("has non-positive durations")

    if (df["days_left"] < 0).any():
        problems.append("has negative days_left")

    if require_target and (df[TARGET] <= 0).any():
        problems.append("has non-positive prices")

    if problems:
        raise DataValidationError("Dataset " + "; ".join(problems))

    return df
