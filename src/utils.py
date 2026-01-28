"""Utility helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd


class TargetDetectionError(ValueError):
    """Raised when the target column cannot be resolved."""


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def _map_booking_status(value: Any) -> int | None:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if "not" in text and "cancel" in text:
        return 0
    if "cancel" in text:
        return 1
    if text in {"no_show", "no show", "checked in", "check-in", "stayed"}:
        return 0
    return None


def detect_target_column(df: pd.DataFrame) -> str:
    cols = {c.lower(): c for c in df.columns}
    if "booking_status" in cols:
        return cols["booking_status"]
    if "is_canceled" in cols:
        return cols["is_canceled"]

    binary_candidates = []
    for col in df.columns:
        values = df[col].dropna().unique()
        if len(values) == 2:
            binary_candidates.append(col)

    if len(binary_candidates) == 1:
        return binary_candidates[0]
    if not binary_candidates:
        raise TargetDetectionError(
            "No binary target column found. Expected 'booking_status' or 'is_canceled'."
        )
    raise TargetDetectionError(
        "Multiple binary columns found. Set target explicitly or rename columns: "
        + ", ".join(binary_candidates)
    )


def prepare_target(df: pd.DataFrame) -> Tuple[pd.Series, Dict[str, Any]]:
    target_col = detect_target_column(df)
    series = df[target_col]

    if target_col.lower() == "booking_status":
        mapped = series.apply(_map_booking_status)
        if mapped.isna().any():
            bad_values = series[mapped.isna()].dropna().unique().tolist()
            raise TargetDetectionError(
                "Unrecognized booking_status values: " + ", ".join(map(str, bad_values))
            )
        return mapped.astype(int), {"column": target_col, "mapping": "cancelled->1"}

    values = series.dropna().unique()
    if set(values).issubset({0, 1}):
        return series.fillna(0).astype(int), {"column": target_col, "mapping": "0/1"}
    if set(values).issubset({True, False}):
        return series.fillna(False).astype(int), {"column": target_col, "mapping": "bool"}

    if series.dtype == object:
        unique_vals = sorted(series.dropna().unique())
        mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
        return series.map(mapping).astype(int), {"column": target_col, "mapping": mapping}

    raise TargetDetectionError(
        f"Unsupported target values for column '{target_col}': {values}"
    )


def drop_target(df: pd.DataFrame) -> pd.DataFrame:
    target_col = detect_target_column(df)
    return df.drop(columns=[target_col])


def drop_known_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    candidates = [
        c for c in df.columns if c.lower() in {"booking_status", "is_canceled", "target"}
    ]
    if not candidates:
        return df
    return df.drop(columns=candidates)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
