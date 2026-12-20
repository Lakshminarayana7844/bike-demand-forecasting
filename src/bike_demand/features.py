"""Feature construction for hourly demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_COLUMNS = ["season", "weathersit", "weekday", "mnth"]
NUMERIC_COLUMNS = ["hr", "yr", "holiday", "workingday", "temp", "atemp", "hum", "windspeed"]
TARGET = "cnt"


def add_cyclical_time_features(df):
    """Add sine/cosine encodings for hour and month."""
    out = df.copy()
    out["hr_sin"] = np.sin(2 * np.pi * out["hr"] / 24.0)
    out["hr_cos"] = np.cos(2 * np.pi * out["hr"] / 24.0)
    out["mnth_sin"] = np.sin(2 * np.pi * (out["mnth"] - 1) / 12.0)
    out["mnth_cos"] = np.cos(2 * np.pi * (out["mnth"] - 1) / 12.0)
    return out


def build_features(df):
    """Return the model matrix and the demand target."""
    frame = add_cyclical_time_features(df)

    feature_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + [
        "hr_sin", "hr_cos", "mnth_sin", "mnth_cos",
    ]
    missing = [c for c in feature_columns if c not in frame.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")

    X = frame[feature_columns].astype(float)
    y = frame[TARGET].astype(float)
    return X, y
