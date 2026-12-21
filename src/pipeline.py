"""Modelling data frame, stratified split and preprocessing pipelines."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.features import (
    HISTORY_FEATURES,
    HISTORY_REQUIRED_COLUMNS,
    TimeFeatureTransformer,
    compute_history_features,
)

TARGET_COLUMN = "is_fraud"
TIMESTAMP_COLUMN = "timestamp"
HISTORY_SNAPSHOT_COLUMNS = ["transaction_id"] + HISTORY_REQUIRED_COLUMNS

NUMERIC_RAW_COLUMNS = [
    "amount",
    "balance_before",
    "failed_pin_attempts",
    "account_age_days",
    "is_new_device",
    "is_new_receiver",
]
CATEGORICAL_COLUMNS = ["txn_type", "channel", "city", "kyc_level"]
NUMERIC_FEATURE_COLUMNS = NUMERIC_RAW_COLUMNS + HISTORY_FEATURES
MODEL_INPUT_COLUMNS = (
    [TIMESTAMP_COLUMN] + NUMERIC_FEATURE_COLUMNS + CATEGORICAL_COLUMNS
)
REQUIRED_RAW_COLUMNS = [
    "timestamp",
    "customer_id",
    "receiver_id",
    "txn_type",
    "channel",
    "city",
    "kyc_level",
    "amount",
    "balance_before",
    "is_new_device",
    "is_new_receiver",
    "failed_pin_attempts",
    "account_age_days",
]
FORBIDDEN_MODEL_COLUMNS = {
    "transaction_id",
    "customer_id",
    "receiver_id",
    "device_id",
    "is_fraud",
    "fraud_pattern",
}


def prepare_model_frame(
    raw_df: pd.DataFrame, history_features: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Attach history features and cast raw columns for the model pipeline.

    When ``history_features`` is given it must have one row per raw row in the
    same order. The helper is shared by training (features computed on the
    full sorted data before splitting) and scoring (features computed from a
    merged history snapshot plus new rows).
    """
    if history_features is None:
        history_features = compute_history_features(raw_df)
    if len(history_features) != len(raw_df):
        raise ValueError(
            "history_features must have the same number of rows as raw_df"
        )
    frame = raw_df.copy()
    for column in HISTORY_FEATURES:
        frame[column] = history_features[column].to_numpy()

    # Booleans become numeric flags for the scaling pipeline; categories stay
    # object dtype so the imputer and one-hot encoder can handle missing values.
    for column in ("is_new_device", "is_new_receiver"):
        frame[column] = frame[column].astype(float)
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype(object)
    return frame


def build_model_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Add causal history features and prepare the modelling frame.

    History features are computed on the time-sorted data before any split,
    using only the current row and earlier rows. They never read the labels.
    """
    missing = [column for column in REQUIRED_RAW_COLUMNS if column not in raw_df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    return prepare_model_frame(raw_df)


def build_prediction_feature_matrix(
    raw_df: pd.DataFrame, history_features: pd.DataFrame
) -> pd.DataFrame:
    """Return the model input matrix for validated prediction rows."""
    prepared = prepare_model_frame(raw_df, history_features)
    return prepared[MODEL_INPUT_COLUMNS].copy()


def build_history_snapshot(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return the label-free past rows needed for causal history features.

    Only the transaction identifier and the six columns required to compute
    history features are kept. Labels and other identifiers are dropped.
    """
    missing = [
        column for column in HISTORY_SNAPSHOT_COLUMNS if column not in raw_df.columns
    ]
    if missing:
        raise ValueError(
            "Cannot build history snapshot; missing columns: " + ", ".join(missing)
        )
    snapshot = raw_df[HISTORY_SNAPSHOT_COLUMNS].copy()
    snapshot["timestamp"] = pd.to_datetime(snapshot["timestamp"])
    return snapshot.reset_index(drop=True)


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model input matrix and integer fraud target."""
    features = frame[MODEL_INPUT_COLUMNS].copy()
    target = frame[TARGET_COLUMN].astype(int).copy()
    return features, target


def split_model_frame(
    frame: pd.DataFrame, seed: int = config.SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a modelling frame into 60/20/20 stratified train/validation/test."""
    total_fraction = (
        config.TRAIN_FRACTION + config.VALIDATION_FRACTION + config.TEST_FRACTION
    )
    if abs(total_fraction - 1.0) > 1e-9:
        raise ValueError("Train, validation and test fractions must sum to 1")

    holdout_fraction = 1.0 - config.TRAIN_FRACTION
    validation_and_test_fraction = (
        config.VALIDATION_FRACTION + config.TEST_FRACTION
    )
    test_share_of_holdout = config.TEST_FRACTION / validation_and_test_fraction

    train_frame, holdout_frame = train_test_split(
        frame,
        test_size=holdout_fraction,
        stratify=frame[TARGET_COLUMN],
        random_state=seed,
    )
    validation_frame, test_frame = train_test_split(
        holdout_frame,
        test_size=test_share_of_holdout,
        stratify=holdout_frame[TARGET_COLUMN],
        random_state=seed,
    )
    return train_frame, validation_frame, test_frame


def make_preprocessor() -> ColumnTransformer:
    """Create the unfitted preprocessing ColumnTransformer.

    Time features are produced by the custom transformer inside the pipeline.
    Numeric columns are median-imputed and scaled; categorical columns are
    most-frequent-imputed and one-hot encoded. Every statistic is learned
    inside ``fit`` on training data only.
    """
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("time", TimeFeatureTransformer(), [TIMESTAMP_COLUMN]),
            ("numeric", numeric_pipeline, NUMERIC_FEATURE_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def make_model_pipeline(estimator: Any) -> Pipeline:
    """Attach the shared preprocessing pipeline to an estimator."""
    return Pipeline(
        [
            ("preprocess", make_preprocessor()),
            ("model", estimator),
        ]
    )


def make_dummy_estimator() -> DummyClassifier:
    """Return the majority-class baseline classifier."""
    return DummyClassifier(strategy="most_frequent", random_state=config.SEED)


def make_supervised_estimator(
    model_name: str, class_weight: str | None
) -> Any:
    """Create an unfitted supervised estimator with the requested class weights."""
    if model_name == "Logistic Regression":
        return LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=config.SEED,
        )
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            class_weight=class_weight,
            random_state=config.SEED,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            class_weight=class_weight,
            random_state=config.SEED,
        )
    raise ValueError(f"Unknown supervised model: {model_name}")


def get_param_grid(model_name: str) -> dict[str, list[Any]]:
    """Return a copy of the small hyperparameter grid for a supervised model."""
    grids: dict[str, dict[str, list[Any]]] = {
        "Logistic Regression": config.LR_PARAM_GRID,
        "Decision Tree": config.DT_PARAM_GRID,
        "Random Forest": config.RF_PARAM_GRID,
    }
    if model_name not in grids:
        raise ValueError(f"Unknown supervised model: {model_name}")
    return {
        parameter: list(values)
        for parameter, values in grids[model_name].items()
    }


def make_isolation_forest_pipeline() -> Pipeline:
    """Return the unsupervised Isolation Forest pipeline (fitted without y)."""
    estimator = IsolationForest(
        n_estimators=config.ISOLATION_FOREST_N_ESTIMATORS,
        max_samples=config.ISOLATION_FOREST_MAX_SAMPLES,
        contamination=config.ISOLATION_FOREST_CONTAMINATION,
        random_state=config.SEED,
    )
    return make_model_pipeline(estimator)
