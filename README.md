# Hotel Reservation Cancellation Prediction (MLOps)

End-to-end, fully containerized MLOps project for predicting hotel booking cancellations using the Kaggle Hotel Reservations dataset.

## Stack
- Python 3.10+
- Docker + Docker Compose
- MLflow (tracking + registry backed by SQLite)
- Prefect 2.x (self-hosted server + worker)
- Evidently (data drift monitoring)
- pandas, numpy, scikit-learn
- pytest, ruff, black

## Repository structure
```
.
|-- .github/workflows/ci.yml
|-- .env.example
|-- .gitignore
|-- Dockerfile
|-- Makefile
|-- README.md
|-- docker-compose.yml
|-- pyproject.toml
|-- data/
|   `-- raw/hotel_reservations.csv
|-- flows/
|   `-- pipeline.py
|-- src/
|   |-- config.py
|   |-- data_ingest.py
|   |-- monitor.py
|   |-- predict_batch.py
|   |-- preprocess.py
|   |-- registry.py
|   |-- train.py
|   `-- utils.py
`-- tests/
    |-- test_preprocess.py
    |-- test_schema.py
    `-- test_train.py
```

## Quickstart (Docker)
1) Ensure the dataset is available at `data/raw/hotel_reservations.csv`.
2) Start all services:
```
docker compose up --build
```
3) Run the pipeline (one-off run):
```
docker compose run --rm hotel-pipeline python -m flows.pipeline
```

## Access UIs
- MLflow UI: http://localhost:5000
- Prefect UI: http://localhost:4200

## Pipeline steps
1) Ingestion: validates dataset and writes `data/processed/validated.csv`
2) Preprocessing: missing values, encoding, stratified splits, processed datasets, reference dataset
3) Training: Logistic Regression + RandomForest, MLflow tracking
4) Registry: registers best model, promotes Staging -> Production (threshold based)
5) Batch inference: uses Production model to predict new bookings
6) Monitoring: Evidently drift report (HTML + JSON)

## Prefect deployment + schedule
The flow file includes a deployment helper:
```
docker compose run --rm hotel-pipeline python -m flows.pipeline --deploy
```
This registers a deployment named `daily` with a Cron schedule of `0 2 * * *` (UTC) on the `default` work queue.

## Batch inference
Place new data at `data/inference/new_bookings.csv`, then run:
```
docker compose run --rm hotel-pipeline python -m predict_batch
```
Predictions are saved to `data/predictions/predictions.csv`.

## Data drift monitoring
The drift report compares `data/reference/reference.csv` to `data/inference/new_bookings.csv`:
```
docker compose run --rm hotel-pipeline python -m monitor
```
Outputs:
- `reports/drift_report.html`
- `reports/drift_report.json`

## Model lifecycle (Staging -> Production)
- Training logs both models to MLflow.
- The best run (by validation ROC-AUC) is registered in the MLflow Model Registry.
- The registry step promotes the version to **Staging**.
- If `best_metric >= PROMOTE_THRESHOLD` (default `0.75`), the same version is promoted to **Production**.

## Local development
```
python -m pip install -e .[dev]
make lint
make format-check
make test
```
