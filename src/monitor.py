"""Data drift monitoring with Evidently."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from config import (
    DRIFT_REPORT_HTML,
    DRIFT_REPORT_JSON,
    DRIFT_THRESHOLD,
    INFERENCE_DIR,
    REFERENCE_DATA_PATH,
)
from utils import drop_known_target_columns, read_csv, ensure_dir


def _extract_drift_share(report: Report) -> float:
    payload = report.as_dict()
    for metric in payload.get("metrics", []):
        result = metric.get("result", {})
        if "share_drifted_features" in result:
            return float(result.get("share_drifted_features", 0.0))
        if "dataset_drift" in result and "share_drifted_features" in result.get(
            "dataset_drift", {}
        ):
            return float(result["dataset_drift"]["share_drifted_features"])
    return 0.0


def run_drift_monitoring(
    reference_path: Path = REFERENCE_DATA_PATH,
    current_path: Path | None = None,
    threshold: float = DRIFT_THRESHOLD,
    raise_on_drift: bool = True,
) -> Tuple[bool, float]:
    current_path = current_path or INFERENCE_DIR / "new_bookings.csv"

    reference = read_csv(reference_path)
    current = read_csv(current_path)

    reference = drop_known_target_columns(reference)
    current = drop_known_target_columns(current)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    ensure_dir(DRIFT_REPORT_HTML.parent)
    report.save_html(DRIFT_REPORT_HTML)
    report.save_json(DRIFT_REPORT_JSON)

    drift_share = _extract_drift_share(report)
    drift_detected = drift_share >= threshold

    if drift_detected and raise_on_drift:
        raise ValueError(
            f"Data drift detected: share_drifted_features={drift_share:.3f} "
            f">= threshold={threshold:.3f}"
        )

    return drift_detected, drift_share


if __name__ == "__main__":
    detected, share = run_drift_monitoring()
    print(f"Drift detected={detected} (share={share:.3f})")
