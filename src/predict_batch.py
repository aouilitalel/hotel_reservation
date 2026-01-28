"""Batch inference using the Production model."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import mlflow
from mlflow.tracking import MlflowClient

from config import INFERENCE_DIR, MODEL_NAME, MLFLOW_TRACKING_URI, PREDICTIONS_DIR
from utils import drop_known_target_columns, read_csv


def _load_production_model() -> Tuple[object, str]:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    for stage in ["Production", "Staging"]:
        versions = client.get_latest_versions(MODEL_NAME, stages=[stage])
        if versions:
            uri = f"models:/{MODEL_NAME}/{stage}"
            return mlflow.sklearn.load_model(uri), stage

    versions = client.get_latest_versions(MODEL_NAME, stages=None)
    if not versions:
        raise ValueError("No model versions found in the registry.")
    latest_version = versions[-1].version
    uri = f"models:/{MODEL_NAME}/{latest_version}"
    return mlflow.sklearn.load_model(uri), "latest"


def predict_batch(input_path: Path | None = None) -> Path:
    input_path = input_path or INFERENCE_DIR / "new_bookings.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Inference file not found at {input_path}")

    df = read_csv(input_path)
    features = drop_known_target_columns(df)

    model, stage = _load_production_model()
    preds = model.predict(features)
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(features)[:, 1]
    else:
        probas = [None] * len(preds)

    output = df.copy()
    output["prediction"] = preds
    output["probability"] = probas

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PREDICTIONS_DIR / "predictions.csv"
    output.to_csv(output_path, index=False)

    print(f"Predictions generated from {stage} model.")
    return output_path


if __name__ == "__main__":
    predict_batch()
