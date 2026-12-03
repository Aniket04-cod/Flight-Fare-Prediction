import pandas as pd
import pytest

from src.FlightPricePrediction.schema import DataValidationError, normalise_columns, validate
from tests.synthetic import make_dataset


def test_valid_dataset_passes():
    assert len(validate(make_dataset(50))) == 50


def test_legacy_classs_column_is_accepted():
    df = make_dataset(10).rename(columns={"class": "classs"})

    assert "class" in normalise_columns(df).columns


def test_missing_column_is_reported():
    with pytest.raises(DataValidationError, match="days_left"):
        validate(make_dataset(10).drop(columns=["days_left"]))


@pytest.mark.parametrize("column, value, message", [
    ("price", 0, "non-positive prices"),
    ("duration", -1, "non-positive durations"),
    ("days_left", -2, "negative days_left"),
])
def test_bad_values_are_rejected(column, value, message):
    df = make_dataset(10)
    df.loc[0, column] = value

    with pytest.raises(DataValidationError, match=message):
        validate(df)


def test_nan_is_rejected():
    df = make_dataset(10)
    df.loc[3, "airline"] = None

    with pytest.raises(DataValidationError, match="missing values"):
        validate(df)


def test_empty_is_rejected():
    with pytest.raises(DataValidationError):
        validate(make_dataset(5).iloc[0:0])


def test_prediction_rows_need_no_target():
    assert len(validate(make_dataset(5).drop(columns=["price"]), require_target=False)) == 5


def test_frame_type():
    assert isinstance(validate(make_dataset(5)), pd.DataFrame)
