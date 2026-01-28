import pandas as pd

import preprocess
from preprocess import preprocess_dataset


def test_preprocess_outputs(tmp_path, monkeypatch):
    df = pd.DataFrame(
        {
            "lead_time": [10, 20, 30, 5, 14, 8, 12, 18, 9, 7],
            "market_segment_type": [
                "Online",
                "Offline",
                "Online",
                "Offline",
                "Online",
                "Offline",
                "Online",
                "Offline",
                "Online",
                "Offline",
            ],
            "avg_price_per_room": [100.0, 120.0, 110.0, 90.0, 95.0, 105.0, 98.0, 115.0, 102.0, 97.0],
            "booking_status": [
                "Canceled",
                "Not_Canceled",
                "Canceled",
                "Not_Canceled",
                "Canceled",
                "Not_Canceled",
                "Canceled",
                "Not_Canceled",
                "Canceled",
                "Not_Canceled",
            ],
        }
    )
    validated = tmp_path / "validated.csv"
    df.to_csv(validated, index=False)

    monkeypatch.setattr(preprocess, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(preprocess, "TRAIN_RAW_PATH", tmp_path / "train_raw.csv")
    monkeypatch.setattr(preprocess, "VAL_RAW_PATH", tmp_path / "val_raw.csv")
    monkeypatch.setattr(preprocess, "TEST_RAW_PATH", tmp_path / "test_raw.csv")
    monkeypatch.setattr(preprocess, "TRAIN_PROCESSED_PATH", tmp_path / "train_processed.csv")
    monkeypatch.setattr(preprocess, "VAL_PROCESSED_PATH", tmp_path / "val_processed.csv")
    monkeypatch.setattr(preprocess, "TEST_PROCESSED_PATH", tmp_path / "test_processed.csv")
    monkeypatch.setattr(preprocess, "REFERENCE_DATA_PATH", tmp_path / "reference.csv")
    monkeypatch.setattr(preprocess, "TARGET_MAPPING_PATH", tmp_path / "target_mapping.json")

    train_path, val_path, test_path = preprocess_dataset(validated)

    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()
    assert (tmp_path / "reference.csv").exists()
