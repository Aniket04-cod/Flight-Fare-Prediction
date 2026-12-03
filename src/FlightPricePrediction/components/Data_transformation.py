"""
Feature preprocessing.

Two encodings, because the right one depends on the model family:

* "onehot"  - for linear models. The original pipeline ordinal-encoded
  nominal columns (airline, cities), which hands a linear model a fake
  ordering like SpiceJet < AirAsia < Vistara.
* "ordinal" - for tree ensembles, which split on thresholds and do not
  need (or benefit from) wide one-hot matrices.

Both tolerate categories never seen in training (a new airline), which the
original encoder rejected with an exception at prediction time.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.FlightPricePrediction.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(kind: str = "ordinal") -> ColumnTransformer:
    if kind == "onehot":
        categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        numeric = StandardScaler()
    elif kind == "ordinal":
        categorical = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
        numeric = "passthrough"
    else:
        raise ValueError(f"Unknown preprocessor kind: {kind!r}")

    return ColumnTransformer(
        [
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("numeric", numeric, NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
