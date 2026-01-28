"""Model training with MLflow tracking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from config import (
    BEST_MODEL_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    TEST_RAW_PATH,
    TRAIN_RAW_PATH,
    VAL_RAW_PATH,
)
from preprocess import build_preprocessor
from utils import drop_target, prepare_target, read_csv, save_json


def _split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    if "target" in df.columns:
        return df.drop(columns=["target"]), df["target"].astype(int)
    target, _ = prepare_target(df)
    return drop_target(df), target


def _evaluate(y_true, y_pred, y_proba) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def train_models(
    train_path: Path = TRAIN_RAW_PATH,
    val_path: Path = VAL_RAW_PATH,
    test_path: Path = TEST_RAW_PATH,
    register_model: bool = True,
    tracking_uri: str | None = None,
) -> Dict[str, str]:
    mlflow.set_tracking_uri(tracking_uri or MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    train_df = read_csv(train_path)
    val_df = read_csv(val_path)
    test_df = read_csv(test_path)

    X_train, y_train = _split_features_target(train_df)
    X_val, y_val = _split_features_target(val_df)
    X_test, y_test = _split_features_target(test_df)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, n_jobs=1, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
    }

    best_metric = -1.0
    best_run_id = None
    best_model_name = None

    for name, estimator in candidates.items():
        with mlflow.start_run(run_name=name) as run:
            preprocessor = build_preprocessor(X_train)
            pipeline = Pipeline(
                steps=[("preprocessor", preprocessor), ("model", estimator)]
            )
            pipeline.fit(X_train, y_train)

            val_probs = pipeline.predict_proba(X_val)[:, 1]
            val_preds = pipeline.predict(X_val)
            test_probs = pipeline.predict_proba(X_test)[:, 1]
            test_preds = pipeline.predict(X_test)

            val_metrics = _evaluate(y_val, val_preds, val_probs)
            test_metrics = _evaluate(y_test, test_preds, test_probs)

            mlflow.log_params(estimator.get_params())
            mlflow.log_metric("val_accuracy", val_metrics["accuracy"])
            mlflow.log_metric("val_f1", val_metrics["f1"])
            mlflow.log_metric("val_precision", val_metrics["precision"])
            mlflow.log_metric("val_recall", val_metrics["recall"])
            mlflow.log_metric("val_roc_auc", val_metrics["roc_auc"])

            mlflow.log_metric("test_accuracy", test_metrics["accuracy"])
            mlflow.log_metric("test_f1", test_metrics["f1"])
            mlflow.log_metric("test_precision", test_metrics["precision"])
            mlflow.log_metric("test_recall", test_metrics["recall"])
            mlflow.log_metric("test_roc_auc", test_metrics["roc_auc"])

            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            if val_metrics["roc_auc"] > best_metric:
                best_metric = val_metrics["roc_auc"]
                best_run_id = run.info.run_id
                best_model_name = name

    result = {
        "best_model": best_model_name or "unknown",
        "best_run_id": best_run_id or "",
        "best_metric": best_metric,
    }

    if register_model and best_run_id:
        try:
            model_uri = f"runs:/{best_run_id}/model"
            client = MlflowClient()
            registered = client.register_model(model_uri, MODEL_NAME)
            result["model_version"] = str(registered.version)
        except Exception as exc:
            result["registry_error"] = str(exc)

    save_json(BEST_MODEL_PATH, result)
    return result


if __name__ == "__main__":
    output = train_models()
    print(json.dumps(output, indent=2))
