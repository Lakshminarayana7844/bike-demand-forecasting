import numpy as np
import pytest

from bike_demand.data import load_hourly, train_test_split_by_date
from bike_demand.features import build_features
from bike_demand.model import evaluate, predict, train_model

DATA = "data/hour.csv"


@pytest.fixture(scope="module")
def split():
    df = load_hourly(DATA)
    train, test = train_test_split_by_date(df, test_days=60)
    X_train, y_train = build_features(train)
    X_test, y_test = build_features(test)
    return X_train, y_train, X_test, y_test


def test_evaluate_returns_expected_metrics():
    y = np.array([10.0, 20.0, 30.0])
    metrics = evaluate(y, y.copy())
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)


def test_evaluate_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        evaluate(np.array([1.0, 2.0]), np.array([1.0]))


def test_model_beats_mean_baseline(split):
    X_train, y_train, X_test, y_test = split
    model = train_model(X_train, y_train)
    preds = predict(model, X_test)

    model_rmse = evaluate(y_test, preds)["rmse"]
    baseline = np.full(len(y_test), y_train.mean())
    baseline_rmse = evaluate(y_test, baseline)["rmse"]

    assert model_rmse < baseline_rmse


def test_predictions_are_non_negative_and_reasonable(split):
    X_train, y_train, X_test, _ = split
    model = train_model(X_train, y_train)
    preds = predict(model, X_test)
    assert np.isfinite(preds).all()
    assert preds.min() >= 0.0
    assert preds.max() < 2000


def test_train_rejects_empty_input():
    import pandas as pd

    with pytest.raises(ValueError):
        train_model(pd.DataFrame(), pd.Series(dtype=float))
