"""Data ingestion and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import ALT_RAW_DATA_PATH, PROCESSED_DIR, RAW_DATA_PATH, VALIDATED_DATA_PATH
from utils import TargetDetectionError, detect_target_column, ensure_dir


def _resolve_raw_path(path: Path | None) -> Path:
    if path and path.exists():
        return path
    if RAW_DATA_PATH.exists():
        return RAW_DATA_PATH
    if ALT_RAW_DATA_PATH.exists():
        return ALT_RAW_DATA_PATH
    raise FileNotFoundError(
        "Dataset not found. Expected at 'data/raw/hotel_reservations.csv'. "
        f"Also checked: {RAW_DATA_PATH} and {ALT_RAW_DATA_PATH}."
    )


def ingest_dataset(raw_path: Path | None = None) -> Path:
    resolved_path = _resolve_raw_path(raw_path)
    df = pd.read_csv(resolved_path)

    if df.empty:
        raise ValueError("Dataset is empty.")
    if df.shape[1] < 2:
        raise ValueError("Dataset must contain at least 2 columns.")

    try:
        _ = detect_target_column(df)
    except TargetDetectionError as exc:
        raise ValueError(str(exc)) from exc

    ensure_dir(PROCESSED_DIR)
    df.to_csv(VALIDATED_DATA_PATH, index=False)
    return VALIDATED_DATA_PATH


if __name__ == "__main__":
    path = ingest_dataset()
    print(f"Validated dataset saved to {path}")
