import pandas as pd
import pytest

from bike_demand.data import load_hourly, train_test_split_by_date

DATA = "data/hour.csv"


@pytest.fixture(scope="module")
def df():
    return load_hourly(DATA)


def test_loads_expected_row_count(df):
    assert len(df) == 17379


def test_date_is_parsed_and_sorted(df):
    assert pd.api.types.is_datetime64_any_dtype(df["dteday"])
    ordered = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    assert df.equals(ordered)


def test_no_missing_target(df):
    assert df["cnt"].notna().all()
    assert (df["cnt"] >= 0).all()


def test_hours_are_in_range(df):
    assert df["hr"].between(0, 23).all()


def test_split_is_time_ordered(df):
    train, test = train_test_split_by_date(df, test_days=60)
    assert train["dteday"].max() < test["dteday"].min()
    assert len(train) + len(test) == len(df)
    assert test["dteday"].nunique() == 60


def test_split_rejects_bad_window(df):
    with pytest.raises(ValueError):
        train_test_split_by_date(df, test_days=0)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_hourly("data/does_not_exist.csv")
