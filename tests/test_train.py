"""Tests for training data loading, feature screening and ratio rule baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, evaluate, pipeline, train


def test_load_raw_dataset_reads_committed_sample() -> None:
    """The sample CSV loads with parsed timestamps and boolean flags."""
    sample_path = config.DATA_SAMPLE_DIR / "transactions_sample.csv"
    frame = train.load_raw_dataset(sample_path)
    assert len(frame) == config.SAMPLE_SIZE
    assert pd.api.types.is_datetime64_any_dtype(frame["timestamp"])
    for column in ("is_new_device", "is_new_receiver", "is_fraud"):
        assert frame[column].dtype == bool
    assert frame["transaction_id"].is_unique


def test_load_raw_dataset_fails_clearly_for_missing_file(tmp_path) -> None:
    """A missing input file raises a helpful FileNotFoundError."""
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="src.generator"):
        train.load_raw_dataset(missing)


def test_feature_auc_screen_on_training_split(
    generated: pd.DataFrame,
) -> None:
    """Every raw/engineered feature has training AUC <= 0.95."""
    model_frame = pipeline.build_model_frame(generated)
    train_frame, _, _ = pipeline.split_model_frame(model_frame, seed=config.SEED)
    screen = train.feature_auc_screen(generated, train_frame.index)

    assert list(screen.columns) == ["feature", "feature_group", "auc"]
    assert set(screen["feature_group"]) == {"raw", "engineered"}
    assert screen["auc"].is_monotonic_decreasing
    assert screen["auc"].max() <= config.MAX_SINGLE_FEATURE_AUC
    assert len(screen) > 30
    assert screen.iloc[0]["feature"] == "amount_sum_1h"


def test_single_ratio_rule_threshold_is_chosen_on_training(
    generated: pd.DataFrame,
) -> None:
    """The ratio rule threshold is selected from training rows only."""
    model_frame = pipeline.build_model_frame(generated)
    train_frame, validation_frame, _ = pipeline.split_model_frame(
        model_frame, seed=config.SEED
    )
    threshold, row, validation_scores, train_median = train.fit_single_ratio_rule(
        train_frame, validation_frame
    )

    train_values = train_frame[config.RULE_BASELINE_FEATURE].astype(float)
    train_target = train_frame["is_fraud"].astype(int)
    expected_median = float(train_values.median())
    expected_threshold = evaluate.tune_threshold_max_f1(
        train_target, train_values.fillna(expected_median)
    )
    assert np.isclose(train_median, expected_median)
    assert np.isclose(threshold, expected_threshold)
    assert row["model"] == f"Single ratio rule ({config.RULE_BASELINE_FEATURE})"
    assert row["imbalance_method"] == "not_applicable"
    assert np.isclose(row["threshold"], expected_threshold, atol=1e-6)
    assert validation_scores.shape == (len(validation_frame),)
    assert row["fp"] + row["tp"] == int(
        (
            validation_scores
            >= row["threshold"] - 1e-12
        ).sum()
    )
