"""Project configuration."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
RAW_DATA_PATH = Path(
    os.getenv("RAW_DATA_PATH", DATA_DIR / "raw" / "hotel_reservations.csv")
)
ALT_RAW_DATA_PATH = DATA_DIR / "RAW" / "hotel_reservations.csv"

PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
INFERENCE_DIR = DATA_DIR / "inference"
PREDICTIONS_DIR = DATA_DIR / "predictions"

VALIDATED_DATA_PATH = PROCESSED_DIR / "validated.csv"
TRAIN_RAW_PATH = PROCESSED_DIR / "train_raw.csv"
VAL_RAW_PATH = PROCESSED_DIR / "val_raw.csv"
TEST_RAW_PATH = PROCESSED_DIR / "test_raw.csv"

TRAIN_PROCESSED_PATH = PROCESSED_DIR / "train_processed.csv"
VAL_PROCESSED_PATH = PROCESSED_DIR / "val_processed.csv"
TEST_PROCESSED_PATH = PROCESSED_DIR / "test_processed.csv"

REFERENCE_DATA_PATH = REFERENCE_DIR / "reference.csv"
TARGET_MAPPING_PATH = PROCESSED_DIR / "target_mapping.json"
BEST_MODEL_PATH = PROCESSED_DIR / "best_model.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
DRIFT_REPORT_HTML = REPORTS_DIR / "drift_report.html"
DRIFT_REPORT_JSON = REPORTS_DIR / "drift_report.json"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"file:{PROJECT_ROOT / 'mlruns'}"
)
MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME", "hotel-reservation-cancellation"
)
MODEL_NAME = os.getenv("MODEL_NAME", "HotelReservationCancellationModel")

DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.3"))
PROMOTE_THRESHOLD = float(os.getenv("PROMOTE_THRESHOLD", "0.75"))

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
