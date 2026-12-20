"""Model training and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_model(X, y):
    """Fit a gradient boosted tree model on the supplied features."""
    if len(X) == 0 or len(X) != len(y):
        raise ValueError("X and y must be non-empty and the same length")

    model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=300,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=42,
    )
    model.fit(X, y)
    return model


def predict(model, X):
    """Predict demand and clip at zero.

    A plain squared-error regressor can output small negative values for quiet
    night hours. Demand cannot be negative, so predictions are clipped.
    """
    raw = model.predict(X)
    return np.clip(raw, 0.0, None)


def evaluate(y_true, y_pred):
    """Return RMSE, MAE and R2 for a set of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
