"""Model registry utilities."""

from __future__ import annotations

import json
from typing import Dict

import mlflow
from mlflow.tracking import MlflowClient

from config import BEST_MODEL_PATH, MLFLOW_TRACKING_URI, MODEL_NAME, PROMOTE_THRESHOLD


def _load_best_model_info() -> Dict[str, str]:
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Best model metadata not found at {BEST_MODEL_PATH}. Run training first."
        )
    return json.loads(BEST_MODEL_PATH.read_text(encoding="utf-8"))


def promote_model() -> Dict[str, str]:
    info = _load_best_model_info()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    version = info.get("model_version")
    if not version:
        latest = client.get_latest_versions(MODEL_NAME, stages=None)
        if not latest:
            raise ValueError("No registered model versions found.")
        version = latest[-1].version

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=version,
        stage="Staging",
        archive_existing_versions=True,
    )

    promotion = "staging"
    best_metric = float(info.get("best_metric", 0.0))
    if best_metric >= PROMOTE_THRESHOLD:
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=version,
            stage="Production",
            archive_existing_versions=True,
        )
        promotion = "production"

    result = {
        "model_name": MODEL_NAME,
        "model_version": str(version),
        "promotion": promotion,
        "best_metric": str(best_metric),
    }
    return result


if __name__ == "__main__":
    output = promote_model()
    print(json.dumps(output, indent=2))
