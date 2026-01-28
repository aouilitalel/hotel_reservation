import pandas as pd

import data_ingest
from data_ingest import ingest_dataset


def test_ingest_validates(tmp_path, monkeypatch):
    df = pd.DataFrame(
        {
            "lead_time": [10, 20, 30, 5],
            "market_segment_type": ["Online", "Offline", "Online", "Offline"],
            "booking_status": ["Canceled", "Not_Canceled", "Canceled", "Not_Canceled"],
        }
    )
    raw_path = tmp_path / "hotel.csv"
    df.to_csv(raw_path, index=False)

    monkeypatch.setattr(data_ingest, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(data_ingest, "VALIDATED_DATA_PATH", tmp_path / "validated.csv")

    output_path = ingest_dataset(raw_path)
    assert output_path.exists()
