"""Loading and basic validation for the hourly bike rental dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
]


def load_hourly(path):
    """Load the hourly rental file and return a typed, date-sorted frame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {missing}")

    df["dteday"] = pd.to_datetime(df["dteday"], format="%Y-%m-%d")
    if "instant" in df.columns:
        df = df.drop(columns=["instant"])

    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)

    if df["cnt"].isna().any():
        raise ValueError("target column cnt contains nulls")
    if (df["cnt"] < 0).any():
        raise ValueError("target column cnt contains negative values")

    return df


def train_test_split_by_date(df, test_days=60):
    """Split into earlier training data and the final `test_days` days."""
    if test_days <= 0:
        raise ValueError("test_days must be positive")

    cutoff = df["dteday"].max() - pd.Timedelta(days=test_days - 1)
    train = df[df["dteday"] < cutoff].reset_index(drop=True)
    test = df[df["dteday"] >= cutoff].reset_index(drop=True)

    if train.empty or test.empty:
        raise ValueError("split produced an empty train or test set")

    return train, test
