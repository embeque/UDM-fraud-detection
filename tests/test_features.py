"""Tests for the shared causal features and time transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src import config
from src.features import (
    ENGINEERED_FEATURES,
    HISTORY_FEATURES,
    TIME_FEATURES,
    TimeFeatureTransformer,
    build_features,
    compute_history_features,
    compute_time_features,
)


def test_time_features_values() -> None:
    """Time features have the expected values on hand-checked timestamps."""
    timestamps = pd.to_datetime(
        [
            "2026-01-01 00:00:00",  # Thursday, night
            "2026-01-03 06:00:00",  # Saturday, start of daytime
            "2026-01-04 22:30:00",  # Sunday
            "2026-01-05 05:59:59",  # Monday, still night
            "2026-01-01 23:00:00",  # Thursday
        ]
    )
    df = pd.DataFrame({"timestamp": timestamps})
    features = compute_time_features(df)
    assert list(features.columns) == TIME_FEATURES
    assert features["hour"].tolist() == [0, 6, 22, 5, 23]
    assert features["day_of_week"].tolist() == [3, 5, 6, 0, 3]
    assert features["is_weekend"].tolist() == [False, True, True, False, False]
    assert features["is_night"].tolist() == [True, False, False, True, False]


def test_time_feature_transformer_works_in_pipeline() -> None:
    """The custom time transformer can be fitted inside a sklearn Pipeline."""
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-01 00:30:00", "2026-01-03 14:00:00"]
            ),
            "other": [1, 2],
        }
    )
    pipeline = Pipeline([("time", TimeFeatureTransformer())])
    transformed = pipeline.fit_transform(df)
    expected = compute_time_features(df).astype(float)
    pd.testing.assert_frame_equal(transformed, expected)
    names = pipeline.named_steps["time"].get_feature_names_out()
    assert list(names) == TIME_FEATURES


def test_history_features_on_handcrafted_rows() -> None:
    """Counts, sums, lags, prior averages and window boundaries are correct."""
    start = pd.Timestamp("2026-01-01 00:00:00")
    seconds = [0, 300, 600, 601, 3600, 3601]
    df = pd.DataFrame(
        {
            "timestamp": [start + pd.Timedelta(seconds=s) for s in seconds],
            "customer_id": ["C1"] * 6,
            "receiver_id": ["R1", "B1", "R1", "R1", "R2", "R1"],
            "txn_type": [
                "transfer",
                "bill_payment",
                "transfer",
                "transfer",
                "transfer",
                "transfer",
            ],
            "amount": [100, 200, 300, 400, 500, 600],
            "balance_before": [1000, 900, 800, 700, 600, 500],
        }
    )
    features = compute_history_features(df)

    assert features["txn_count_10min"].tolist() == [1, 1, 2, 2, 1, 2]
    assert features["txn_count_1h"].tolist() == [1, 1, 2, 3, 4, 4]
    assert features["amount_sum_1h"].tolist() == [
        100.0,
        100.0,
        400.0,
        800.0,
        1300.0,
        1800.0,
    ]
    assert np.isnan(features.loc[0, "seconds_since_prev_txn"])
    assert features["seconds_since_prev_txn"].iloc[1:].tolist() == [
        300.0,
        300.0,
        1.0,
        2999.0,
        1.0,
    ]
    # Fewer than 5 prior rows -> missing average and ratio.
    assert features["cust_avg_amount_prior"].iloc[:5].isna().all()
    assert features["amount_to_cust_avg"].iloc[:5].isna().all()
    # Row 5 has 5 prior rows: mean of 100..500 = 300.
    assert features.loc[5, "cust_avg_amount_prior"] == 300.0
    assert features.loc[5, "amount_to_cust_avg"] == 2.0
    assert features.loc[0, "amount_to_balance"] == 0.1
    assert features.loc[5, "amount_to_balance"] == 1.2


def test_history_features_align_after_shuffling_rows() -> None:
    """Outputs follow input rows even when timestamps arrive out of order."""
    start = pd.Timestamp("2026-01-01 00:00:00")
    df = pd.DataFrame(
        {
            "timestamp": [
                start + pd.Timedelta(minutes=m) for m in [10, 0, 5, 20, 30, 40]
            ],
            "customer_id": ["C1"] * 6,
            "receiver_id": ["R1"] * 6,
            "txn_type": ["transfer"] * 6,
            "amount": [300, 100, 200, 400, 500, 600],
            "balance_before": [1000] * 6,
        }
    )
    ordered = compute_history_features(df)
    shuffled = df.sample(frac=1.0, random_state=config.SEED)
    shuffled_features = compute_history_features(shuffled)
    pd.testing.assert_frame_equal(
        shuffled_features.loc[df.index], ordered.loc[df.index]
    )


def test_distinct_senders_to_receiver_window() -> None:
    """Distinct senders count a sender once per rolling 24h window."""
    start = pd.Timestamp("2026-01-01 00:00:00")
    rows = [
        (0, "C1"),
        (3600, "C1"),
        (7200, "C2"),
        (24 * 3600, "C3"),
        (24 * 3600 + 1, "C4"),
        (26 * 3600 + 1, "C5"),
    ]
    df = pd.DataFrame(
        {
            "timestamp": [start + pd.Timedelta(seconds=s) for s, _ in rows],
            "customer_id": [c for _, c in rows],
            "receiver_id": ["R1"] * len(rows),
            "txn_type": ["transfer"] * len(rows),
            "amount": [100] * len(rows),
            "balance_before": [1000] * len(rows),
        }
    )
    features = compute_history_features(df)
    assert features["distinct_senders_to_receiver_24h"].tolist() == [
        1,
        1,
        2,
        3,
        4,
        3,
    ]


def test_features_are_causal_when_future_rows_are_appended(
    generated: pd.DataFrame,
) -> None:
    """Appending future transactions changes no earlier feature value."""
    raw = generated.drop(columns=["is_fraud", "fraud_pattern"]).copy()
    base_features = build_features(raw)

    last_time = raw["timestamp"].max()
    future = pd.DataFrame(
        {
            "transaction_id": ["FUTURE001", "FUTURE002"],
            "timestamp": [
                last_time + pd.Timedelta(seconds=1),
                last_time + pd.Timedelta(seconds=2),
            ],
            "customer_id": [
                raw["customer_id"].iloc[-1],
                raw["customer_id"].iloc[-1],
            ],
            "receiver_id": [
                raw["receiver_id"].iloc[-1],
                raw["receiver_id"].iloc[-1],
            ],
            "txn_type": ["transfer", "transfer"],
            "channel": ["app", "app"],
            "city": ["Multan", "Multan"],
            "kyc_level": ["verified", "verified"],
            "amount": [999_999, 999_998],
            "balance_before": [1_000_000, 1_000_000],
            "device_id": ["D99999", "D99999"],
            "is_new_device": [True, False],
            "is_new_receiver": [True, False],
            "failed_pin_attempts": [5, 0],
            "account_age_days": [0, 0],
        }
    )
    extended = pd.concat([raw, future], ignore_index=True)
    extended_features = build_features(extended)
    pd.testing.assert_frame_equal(
        extended_features.iloc[: len(raw)], base_features
    )


def test_features_never_use_labels_or_identifiers(
    generated: pd.DataFrame,
) -> None:
    """Labels, IDs and raw timestamp never appear in the feature frame."""
    with_labels = build_features(generated)
    without_labels = build_features(
        generated.drop(columns=["is_fraud", "fraud_pattern"])
    )
    flipped = generated.copy()
    flipped["is_fraud"] = ~flipped["is_fraud"]
    flipped["fraud_pattern"] = "changed_label"
    with_flipped = build_features(flipped)

    pd.testing.assert_frame_equal(with_labels, without_labels)
    pd.testing.assert_frame_equal(with_labels, with_flipped)
    assert list(with_labels.columns) == ENGINEERED_FEATURES
    assert len(ENGINEERED_FEATURES) == 12
    forbidden = {
        "transaction_id",
        "customer_id",
        "receiver_id",
        "device_id",
        "timestamp",
        "is_fraud",
        "fraud_pattern",
    }
    assert forbidden.isdisjoint(with_labels.columns)
    assert len(TIME_FEATURES) == 4
    assert len(HISTORY_FEATURES) == 8


def test_feature_invariants_and_missing_rule(generated: pd.DataFrame) -> None:
    """Ranges, missing-value patterns and non-negativity hold on generated data."""
    features = build_features(generated)
    assert set(features.columns) == set(ENGINEERED_FEATURES)
    assert features["hour"].between(0, 23).all()
    assert features["day_of_week"].between(0, 6).all()
    assert (features["is_weekend"] == (features["day_of_week"] >= 5)).all()
    assert (features["is_night"] == (features["hour"] < 6)).all()
    assert (features["txn_count_10min"] >= 0).all()
    assert (features["txn_count_10min"] <= features["txn_count_1h"]).all()
    assert (features["amount_sum_1h"] >= 0).all()
    assert (
        features["distinct_senders_to_receiver_24h"] >= 1
    ).all()
    assert (
        features["seconds_since_prev_txn"].dropna() >= 0
    ).all()
    assert (features["cust_avg_amount_prior"].dropna() > 0).all()
    assert (features["amount_to_cust_avg"].dropna() > 0).all()
    assert (features["amount_to_balance"].dropna() > 0).all()

    n_customers = generated["customer_id"].nunique()
    assert features["seconds_since_prev_txn"].isna().sum() == n_customers
    assert features["cust_avg_amount_prior"].isna().sum() == 5 * n_customers
    assert features["amount_to_cust_avg"].isna().sum() == 5 * n_customers
    assert features["amount_to_cust_avg"].isna().equals(
        features["cust_avg_amount_prior"].isna()
    )


def test_no_engineered_feature_nearly_separates_classes(
    generated: pd.DataFrame,
) -> None:
    """No engineered feature alone has ROC-AUC above 0.95 (L2/L5 realism)."""
    features = build_features(generated)
    target = generated["is_fraud"]
    for column in ENGINEERED_FEATURES:
        values = features[column].astype(float)
        filled = values.fillna(values.median())
        auc = roc_auc_score(target, filled)
        assert auc <= 0.95, f"{column} AUC {auc:.4f}"
