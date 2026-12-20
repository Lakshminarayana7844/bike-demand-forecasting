.PHONY: test train docker

test:
	PYTHONPATH=src python -m pytest -q

train:
	PYTHONPATH=src python -m bike_demand.cli --data data/hour.csv --out metrics.json

docker:
	docker build -t bike-demand-forecasting .
	docker run --rm bike-demand-forecasting
