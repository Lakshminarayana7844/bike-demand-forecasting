import numpy as np
import pytest

from bike_demand.data import load_hourly
from bike_demand.features import add_cyclical_time_features, build_features

DATA = "data/hour.csv"


@pytest.fixture(scope="module")
def df():
    return load_hourly(DATA)


def test_feature_matrix_shape(df):
    X, y = build_features(df)
    assert len(X) == len(df) == len(y)
    assert X.shape[1] == 16


def test_no_target_leakage(df):
    X, _ = build_features(df)
    for leaked in ["cnt", "casual", "registered"]:
        assert leaked not in X.columns


def test_cyclical_encodings_are_bounded(df):
    frame = add_cyclical_time_features(df)
    for col in ["hr_sin", "hr_cos", "mnth_sin", "mnth_cos"]:
        assert frame[col].between(-1.0, 1.0).all()


def test_midnight_and_noon_are_opposite(df):
    frame = add_cyclical_time_features(df)
    midnight = frame[frame["hr"] == 0]["hr_cos"].iloc[0]
    noon = frame[frame["hr"] == 12]["hr_cos"].iloc[0]
    assert np.isclose(midnight, 1.0)
    assert np.isclose(noon, -1.0)


def test_all_features_numeric(df):
    X, _ = build_features(df)
    assert all(str(dtype).startswith("float") for dtype in X.dtypes)


def test_missing_column_raises(df):
    with pytest.raises(ValueError):
        build_features(df.drop(columns=["windspeed"]))
