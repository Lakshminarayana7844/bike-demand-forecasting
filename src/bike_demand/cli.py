"""Command line entry point: train, evaluate and report metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_hourly, train_test_split_by_date
from .features import build_features
from .model import evaluate, predict, train_model


def run(data_path, test_days=60):
    df = load_hourly(data_path)
    train, test = train_test_split_by_date(df, test_days=test_days)

    X_train, y_train = build_features(train)
    X_test, y_test = build_features(test)

    model = train_model(X_train, y_train)
    preds = predict(model, X_test)

    metrics = evaluate(y_test, preds)
    metrics.update({
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_days": int(test_days),
        "test_start": str(test["dteday"].min().date()),
        "test_end": str(test["dteday"].max().date()),
        "mean_demand_test": float(y_test.mean()),
    })
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bike demand forecasting")
    parser.add_argument("--data", default="data/hour.csv", help="path to hour.csv")
    parser.add_argument("--test-days", type=int, default=60)
    parser.add_argument("--out", default=None, help="optional path for metrics JSON")
    args = parser.parse_args(argv)

    metrics = run(args.data, test_days=args.test_days)
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
