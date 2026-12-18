.PHONY: help install data features train serving all test lint format up publish-check experiment analyze

help:  ## Show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Install the package, pipeline and dev tools, and the git hooks
	pip install -e ".[pipeline]" -r requirements-dev.txt
	pre-commit install

data:  ## Download TLC data and weather, build the zone x hour panel (~1 h)
	python -m lyft_demand.data.download
	python -m lyft_demand.data.monthly_counts
	python -m lyft_demand.data.panel
	python -m lyft_demand.data.weather

features:  ## Build data/features.parquet
	python -m lyft_demand.features

train:  ## Train the model and save models/lgbm_demand.txt
	python -m lyft_demand.modeling.train

serving:  ## Export the files the API serves
	python -m lyft_demand.serving_data
	python -m lyft_demand.geo

all: data features train serving  ## Rebuild everything from raw data

experiment:  ## Cluster zones, run the power analysis and simulate the switchback (~1 min)
	python -m lyft_demand.experiment.power

analyze:  ## Analyse the simulated experiment: CIs, CUPED, robustness, subgroups
	python -m lyft_demand.experiment.analyze

test:  ## Run the tests
	pytest -v

lint:  ## Check code style
	ruff check .
	ruff format --check .

format:  ## Fix code style
	ruff check --fix .
	ruff format .

up:  ## Run the API and dashboard locally in Docker
	docker compose up --build

publish-check:  ## Is the repository ready to publish?
	python tools/check_standard.py
