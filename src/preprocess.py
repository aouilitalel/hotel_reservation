"""Preprocessing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import (
    PROCESSED_DIR,
    RANDOM_SEED,
    REFERENCE_DATA_PATH,
    TARGET_MAPPING_PATH,
    TEST_PROCESSED_PATH,
    TEST_RAW_PATH,
    TRAIN_PROCESSED_PATH,
    TRAIN_RAW_PATH,
    VALIDATED_DATA_PATH,
    VAL_PROCESSED_PATH,
    VAL_RAW_PATH,
)
from utils import drop_target, ensure_dir, prepare_target, read_csv, save_json


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = [c for c in df.columns if c not in categorical_cols]

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def _save_processed(
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
    y: pd.Series,
    path: Path,
) -> None:
    features = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()
    df_out = pd.DataFrame(features, columns=feature_names)
    df_out["target"] = y.to_numpy()
    df_out.to_csv(path, index=False)


def _save_reference_frame(X: pd.DataFrame) -> None:
    reference = X.copy()
    for col in reference.columns:
        if reference[col].dtype == object:
            reference[col] = reference[col].fillna("missing")
        else:
            reference[col] = reference[col].fillna(reference[col].median())
    ensure_dir(REFERENCE_DATA_PATH.parent)
    reference.to_csv(REFERENCE_DATA_PATH, index=False)


def preprocess_dataset(validated_path: Path | None = None) -> Tuple[Path, Path, Path]:
    path = validated_path or VALIDATED_DATA_PATH
    df = read_csv(path)

    target, mapping = prepare_target(df)
    X = drop_target(df)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        target,
        test_size=0.3,
        random_state=RANDOM_SEED,
        stratify=target,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=y_temp,
    )

    ensure_dir(PROCESSED_DIR)

    train_raw = X_train.copy()
    val_raw = X_val.copy()
    test_raw = X_test.copy()
    train_raw["target"] = y_train.to_numpy()
    val_raw["target"] = y_val.to_numpy()
    test_raw["target"] = y_test.to_numpy()

    train_raw.to_csv(TRAIN_RAW_PATH, index=False)
    val_raw.to_csv(VAL_RAW_PATH, index=False)
    test_raw.to_csv(TEST_RAW_PATH, index=False)

    preprocessor = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    _save_processed(preprocessor, X_train, y_train, TRAIN_PROCESSED_PATH)
    _save_processed(preprocessor, X_val, y_val, VAL_PROCESSED_PATH)
    _save_processed(preprocessor, X_test, y_test, TEST_PROCESSED_PATH)

    joblib.dump(preprocessor, PROCESSED_DIR / "preprocessor.joblib")
    save_json(TARGET_MAPPING_PATH, mapping)
    _save_reference_frame(X_train)

    return TRAIN_PROCESSED_PATH, VAL_PROCESSED_PATH, TEST_PROCESSED_PATH


if __name__ == "__main__":
    preprocess_dataset()
    print("Preprocessing complete.")
