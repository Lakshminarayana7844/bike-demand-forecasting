# Bike demand forecasting

Hourly bike rental demand is a forecasting problem with a strong daily rhythm:
commute peaks in the morning and evening, quiet nights, and weather that pushes
demand up or down. This project builds a model that predicts the number of
rentals in a given hour from calendar and weather inputs, and it reports honest
out-of-sample numbers on a held-out period.

## Data

The dataset is the UCI Bike Sharing Dataset (hourly file, `data/hour.csv`), 17,379
rows covering 2011-01-01 to 2012-12-31. Each row is one hour with weather
readings (normalised temperature, feels-like temperature, humidity, wind speed),
calendar fields (season, month, hour, holiday, weekday, working day, weather
situation) and the rental counts: casual, registered and total.

Source: UCI Machine Learning Repository, Bike Sharing Dataset (Fanaee-T and
Gama, 2013). The file is included in the repo so the project runs without any
download step.

## Approach

1. Load and validate the file, parse dates, sort by date and hour.
2. Split by time: the last 60 days are the test set, everything before is
   training. A random split would leak future information into training, which
   makes the reported error meaningless for a forecasting task.
3. Build features from weather, calendar and hour, plus sine and cosine
   encodings for hour and month so that 23:00 and 00:00 sit next to each other
   instead of at opposite ends of a number line.
4. Fit a gradient boosted tree model (`HistGradientBoostingRegressor`).
5. Report RMSE, MAE and R2 on the held-out period, and compare against a
   mean-demand baseline.

Casual and registered counts are excluded from the features: they add up to the
target, so using them would leak the answer.

## Results

Run `make train` (or the CLI command below) to reproduce. On the last 60 days:

Test window: 2012-11-02 to 2012-12-31 (1,436 hours). Mean demand in that window
is 188 rentals per hour.

| model | RMSE | MAE | R2 |
| --- | --- | --- | --- |
| gradient boosted trees | 67.6 | 42.2 | 0.849 |
| mean baseline | 173.7 | 139.9 | 0.000 |

The model cuts RMSE by about 61% against predicting the average. Numbers are
printed by the CLI and written to `metrics.json`. They cover the last 60 days
only, which is a small window and a real limitation.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m bike_demand.cli --data data/hour.csv --out metrics.json
```

Tests:

```bash
PYTHONPATH=src python -m pytest -q
```

Docker:

```bash
docker build -t bike-demand-forecasting .
docker run --rm bike-demand-forecasting
```

## Layout

```
data/hour.csv            hourly dataset
src/bike_demand/data.py  loading, validation, time-based split
src/bike_demand/features.py  feature construction
src/bike_demand/model.py training and metrics
src/bike_demand/cli.py   command line entry point
tests/                   unit tests for data, features and model
Dockerfile               runs the test suite in a container
.github/workflows/ci.yml CI on push and pull request
```

## Limitations

- Two years of data from one city; the model will not transfer to another city
  or a different bike scheme without retraining.
- The 60-day test window covers late autumn and early winter, so it does not
  test summer behaviour.
- Weather is recorded, not forecast. In a live system the model would need
  forecast inputs, and error would grow with the forecast horizon.
- No holiday calendar beyond the dataset's binary flag, and no station-level
  detail: this predicts system-wide hourly demand, not per-dock availability.

## License

Code: MIT. Dataset: see the UCI dataset page for its terms.
