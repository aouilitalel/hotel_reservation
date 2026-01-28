.PHONY: lint format format-check test run-flow deploy docker-build docker-up

lint:
	python -m ruff src tests flows

format:
	python -m black src tests flows

format-check:
	python -m black --check src tests flows

test:
	python -m pytest

run-flow:
	python -m flows.pipeline

deploy:
	python -m flows.pipeline --deploy

docker-build:
	docker build -t hotel-pipeline .

docker-up:
	docker compose up --build
