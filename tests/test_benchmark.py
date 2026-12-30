"""Tests for the Experiment B PaySim benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import benchmark, config, evaluate, pipeline


def make_small_raw() -> pd.DataFrame:
    """Build a small PaySim-shaped raw frame with known destination history."""
    rows = [
        (1, "TRANSFER", 100.0, "C1", "C10", 0, 0),
        (1, "CASH_OUT", 50.0, "C2", "M1", 0, 0),
        (2, "TRANSFER", 200.0, "C1", "C10", 1, 0),
        (2, "TRANSFER", 300.0, "C3", "C10", 0, 0),
        (3, "CASH_OUT", 400.0, "C4", "M1", 0, 0),
        (4, "PAYMENT", 500.0, "C5", "M1", 0, 0),
        (1, "TRANSFER", 600.0, "C6", "C10", 0, 0),
        (2, "CASH_OUT", 700.0, "C7", "C10", 0, 0),
    ]
    raw = pd.DataFrame(
        rows,
        columns=[
            "step",
            "type",
            "amount",
            "nameOrig",
            "nameDest",
            "isFraud",
            "isFlaggedFraud",
        ],
    )
    raw["type"] = raw["type"].astype("category")
    return raw


def make_benchmark_like_frame(n_rows: int = 1_000, fraud_rows: int = 50) -> pd.DataFrame:
    """Build a small frame with every benchmark feature column and labels."""
    rng = np.random.default_rng(config.SEED)
    target = np.zeros(n_rows, dtype=int)
    target[:fraud_rows] = 1
    rng.shuffle(target)
    frame = pd.DataFrame(
        {
            "type": ["TRANSFER"] * n_rows,
            "amount": rng.uniform(10.0, 1_000.0, size=n_rows),
            "log_amount": rng.uniform(2.0, 7.0, size=n_rows),
            "hour": rng.integers(0, 24, size=n_rows),
            "dest_is_merchant": rng.integers(0, 2, size=n_rows),
            "dest_prior_txn_count": rng.integers(0, 20, size=n_rows),
            "dest_prior_amount_sum": rng.uniform(0.0, 10_000.0, size=n_rows),
            "amount_to_dest_prior_mean": rng.uniform(0.0, 5.0, size=n_rows),
            "is_fraud": target,
            "existing_rule_flag": 0,
        }
    )
    frame["amount_to_dest_prior_mean"] = frame[
        "amount_to_dest_prior_mean"
    ].where(frame["dest_prior_txn_count"] > 0)
    return frame


def test_load_paysim_dataset_uses_explicit_dtypes_and_omits_balances() -> None:
    """The loader validates the schema and never loads the balance columns."""
    frame = benchmark.load_paysim_dataset(config.PAYSIM_SAMPLE_PATH)

    assert len(frame) == config.PAYSIM_SAMPLE_ROWS
    assert list(frame.columns) == benchmark.PAYSIM_WORKING_COLUMNS
    assert str(frame["step"].dtype) == "int32"
    assert str(frame["amount"].dtype) == "float64"
    assert isinstance(frame["type"].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_string_dtype(frame["nameOrig"])
    assert str(frame["isFraud"].dtype) == "int8"
    assert str(frame["isFlaggedFraud"].dtype) == "int8"
    for column in (
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ):
        assert column not in frame.columns
    assert int(frame["isFraud"].sum()) == 13
    assert not frame.isna().any().any()


def test_loader_fails_clearly_for_missing_file_missing_column_and_empty(
    tmp_path: Path,
) -> None:
    """Bad inputs raise clear errors instead of failing later in modelling."""
    missing_path = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="PaySim file not found"):
        benchmark.load_paysim_dataset(missing_path)

    missing_column = tmp_path / "missing_column.csv"
    raw = pd.read_csv(config.PAYSIM_SAMPLE_PATH).drop(columns=["amount"])
    raw.to_csv(missing_column, index=False)
    with pytest.raises(ValueError, match="amount"):
        benchmark.load_paysim_dataset(missing_column)

    empty = tmp_path / "empty.csv"
    pd.DataFrame(columns=benchmark.PAYSIM_ALL_COLUMNS).to_csv(
        empty, index=False
    )
    with pytest.raises(ValueError, match="no data rows"):
        benchmark.load_paysim_dataset(empty)


def test_excluded_columns_are_never_model_features() -> None:
    """Every required excluded column raises when passed as a feature."""
    assert benchmark.PAYSIM_FEATURE_COLUMNS == [
        "type",
        "amount",
        "log_amount",
        "hour",
        "dest_is_merchant",
        "dest_prior_txn_count",
        "dest_prior_amount_sum",
        "amount_to_dest_prior_mean",
    ]
    assert set(benchmark.PAYSIM_FEATURE_COLUMNS).isdisjoint(
        benchmark.PAYSIM_EXCLUDED_COLUMNS
    )
    assert set(benchmark.PAYSIM_EXCLUDED_COLUMNS) == {
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFlaggedFraud",
        "nameOrig",
        "nameDest",
    }
    benchmark.assert_excluded_columns_absent(benchmark.PAYSIM_FEATURE_COLUMNS)
    for column in list(benchmark.PAYSIM_EXCLUDED_COLUMNS) + [
        "step",
        "is_fraud",
        "existing_rule_flag",
    ]:
        with pytest.raises(ValueError, match="Forbidden PaySim columns"):
            benchmark.assert_excluded_columns_absent(
                benchmark.PAYSIM_FEATURE_COLUMNS + [column]
            )

    raw = make_small_raw()
    raw["oldbalanceOrg"] = 1.0
    raw["newbalanceOrig"] = 2.0
    raw["oldbalanceDest"] = 3.0
    raw["newbalanceDest"] = 4.0
    base = benchmark.build_benchmark_frame(raw)
    changed = raw.copy()
    changed["oldbalanceOrg"] = 9_999_999.0
    changed["newbalanceOrig"] = -5.0
    changed["oldbalanceDest"] = 123.0
    changed["newbalanceDest"] = 456.0
    changed["isFlaggedFraud"] = 1
    altered = benchmark.build_benchmark_frame(changed)
    pd.testing.assert_frame_equal(
        base[benchmark.PAYSIM_FEATURE_COLUMNS],
        altered[benchmark.PAYSIM_FEATURE_COLUMNS],
    )
    assert "oldbalanceOrg" not in base.columns
    assert "nameOrig" not in base.columns
    assert "nameDest" not in base.columns
    assert "isFlaggedFraud" not in base.columns

    features, target = benchmark.split_paysim_features_target(base)
    assert list(features.columns) == benchmark.PAYSIM_FEATURE_COLUMNS
    assert set(features.columns).isdisjoint(
        benchmark.PAYSIM_FORBIDDEN_FEATURE_COLUMNS
    )
    assert len(features) == len(target) == len(base)


def test_destination_history_is_causal_strictly_earlier_and_label_free() -> None:
    """Same-step rows do not see each other and future rows change no history."""
    raw = make_small_raw()
    features = benchmark.compute_paysim_features(raw)

    # C10 step 1 has two rows (100 and 600); neither sees the other.
    assert features.loc[0, "dest_prior_txn_count"] == 0
    assert features.loc[6, "dest_prior_txn_count"] == 0
    assert features.loc[0, "dest_prior_amount_sum"] == 0.0
    assert np.isnan(features.loc[0, "amount_to_dest_prior_mean"])

    # Both C10 step 2 rows see both step 1 rows (count 2, sum 700) and not
    # each other, even though row 3 follows row 2 in the frame.
    assert features.loc[2, "dest_prior_txn_count"] == 2
    assert features.loc[3, "dest_prior_txn_count"] == 2
    assert features.loc[2, "dest_prior_amount_sum"] == 700.0
    assert features.loc[3, "dest_prior_amount_sum"] == 700.0
    assert np.isclose(
        features.loc[2, "amount_to_dest_prior_mean"], 200.0 / 350.0
    )
    assert np.isclose(
        features.loc[3, "amount_to_dest_prior_mean"], 300.0 / 350.0
    )

    # M1 step 3 sees the M1 step 1 row (count 1, sum 50).
    assert features.loc[4, "dest_prior_txn_count"] == 1
    assert features.loc[4, "dest_prior_amount_sum"] == 50.0
    assert np.isclose(features.loc[4, "amount_to_dest_prior_mean"], 8.0)
    assert features.loc[4, "dest_is_merchant"] == 1
    assert features.loc[0, "dest_is_merchant"] == 0
    assert features.loc[0, "hour"] == 1
    assert features.loc[5, "hour"] == 4
    assert np.isclose(features.loc[0, "log_amount"], np.log1p(100.0))

    future = pd.DataFrame(
        {
            "step": [10, 10],
            "type": pd.Categorical(["TRANSFER", "CASH_OUT"]),
            "amount": [99_999.0, 88_888.0],
            "nameOrig": ["C99", "C100"],
            "nameDest": ["C10", "M1"],
            "isFraud": [1, 1],
            "isFlaggedFraud": [0, 0],
        }
    )
    extended = pd.concat([raw, future], ignore_index=True)
    extended_features = benchmark.compute_paysim_features(extended)
    pd.testing.assert_frame_equal(
        features, extended_features.iloc[: len(raw)].reset_index(drop=True)
    )

    flipped = raw.copy()
    flipped["isFraud"] = 1 - flipped["isFraud"]
    flipped["isFlaggedFraud"] = 1 - flipped["isFlaggedFraud"]
    pd.testing.assert_frame_equal(
        benchmark.compute_paysim_features(raw),
        benchmark.compute_paysim_features(flipped),
    )


def test_stratified_sample_is_reproducible_and_preserves_rate() -> None:
    """The sample is seeded, stratified, ordered and has the requested size."""
    rng = np.random.default_rng(config.SEED)
    target = np.zeros(20_000, dtype=int)
    target[:260] = 1
    rng.shuffle(target)
    frame = pd.DataFrame({"row_id": np.arange(20_000), "is_fraud": target})

    first = benchmark.take_stratified_sample(frame, 2_000, seed=config.SEED)
    second = benchmark.take_stratified_sample(frame, 2_000, seed=config.SEED)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 2_000
    assert first["row_id"].is_monotonic_increasing
    assert 25 <= int(first["is_fraud"].sum()) <= 27
    assert abs(float(first["is_fraud"].mean()) - 0.013) < 0.003

    different = benchmark.take_stratified_sample(
        frame, 2_000, seed=config.SEED + 1
    )
    assert not first["row_id"].equals(different["row_id"])

    all_rows = benchmark.take_stratified_sample(frame, 25_000, seed=config.SEED)
    assert len(all_rows) == len(frame)
    assert list(all_rows.index) == list(range(len(frame)))

    with pytest.raises(ValueError, match="positive"):
        benchmark.take_stratified_sample(frame, 0, seed=config.SEED)


def test_split_is_stratified_60_20_20_and_excludes_forbidden_columns() -> None:
    """PaySim reuses the shared seeded stratified 60/20/20 split."""
    frame = make_benchmark_like_frame(n_rows=1_000, fraud_rows=50)
    train, validation, test = pipeline.split_model_frame(
        frame, seed=config.SEED
    )
    assert (len(train), len(validation), len(test)) == (600, 200, 200)
    assert (
        int(train["is_fraud"].sum())
        + int(validation["is_fraud"].sum())
        + int(test["is_fraud"].sum())
        == 50
    )
    assert set(train.index).isdisjoint(validation.index)
    assert set(train.index).isdisjoint(test.index)
    assert set(validation.index).isdisjoint(test.index)
    repeated = pipeline.split_model_frame(frame, seed=config.SEED)
    for original, again in zip((train, validation, test), repeated):
        pd.testing.assert_frame_equal(original, again)

    features, target = benchmark.split_paysim_features_target(validation)
    assert list(features.columns) == benchmark.PAYSIM_FEATURE_COLUMNS
    assert set(features.columns).isdisjoint(
        benchmark.PAYSIM_FORBIDDEN_FEATURE_COLUMNS
    )
    assert str(target.dtype) == "int64"
    assert len(features) == len(target) == len(validation)


def test_single_amount_rule_threshold_is_chosen_on_training_only() -> None:
    """The amount rule threshold comes from training labels, not validation."""
    frame = make_benchmark_like_frame(n_rows=500, fraud_rows=25)
    train, validation, _test = pipeline.split_model_frame(
        frame, seed=config.SEED
    )
    threshold, row, validation_scores = benchmark.fit_single_amount_rule(
        train, validation
    )
    expected = evaluate.tune_threshold_max_f1(
        train["is_fraud"].astype(int), train["amount"].to_numpy()
    )
    assert np.isclose(threshold, expected)
    assert np.allclose(validation_scores, validation["amount"].to_numpy())
    assert row["experiment"] == config.EXPERIMENT_B_NAME
    assert row["model"] == "Single amount rule (amount)"
    assert row["imbalance_method"] == "not_applicable"
    assert np.isclose(row["threshold"], expected, atol=1e-6)
    assert row["fp"] + row["tp"] == int(
        (validation_scores >= row["threshold"] - 1e-12).sum()
    )

    modified_validation = validation.copy()
    modified_validation["is_fraud"] = 1 - modified_validation["is_fraud"]
    modified_threshold, _row, _scores = benchmark.fit_single_amount_rule(
        train, modified_validation
    )
    assert np.isclose(modified_threshold, threshold)


def test_existing_rule_baseline_row_uses_hard_flags_and_blank_pr_auc() -> None:
    """IsFlaggedFraud is reported as a hard-flag baseline row, not a feature."""
    frame = pd.DataFrame(
        {
            "is_fraud": [1, 0, 1, 0],
            "existing_rule_flag": [1, 0, 0, 0],
        }
    )
    row = benchmark.existing_rule_result_row(frame, config.EXPERIMENT_B_NAME)
    assert row["model"] == "Existing rule (isFlaggedFraud)"
    assert row["imbalance_method"] == "not_applicable"
    assert row["threshold"] == "flagged==1"
    assert row["tp"] == 1
    assert row["fp"] == 0
    assert row["fn"] == 1
    assert row["tn"] == 2
    assert np.isclose(row["precision"], 1.0)
    assert np.isclose(row["recall"], 0.5)
    assert np.isclose(row["f1"], 2.0 / 3.0, atol=1e-4)
    assert np.isnan(row["pr_auc"])


def test_preprocessor_and_model_factories_use_only_allowed_features() -> None:
    """The PaySim ColumnTransformer references only allowed feature columns."""
    preprocessor = benchmark.make_paysim_preprocessor()
    transformers = {
        name: list(columns) for name, _transformer, columns in
        preprocessor.transformers
    }
    assert transformers["numeric"] == benchmark.PAYSIM_NUMERIC_FEATURES
    assert transformers["categorical"] == benchmark.PAYSIM_CATEGORICAL_FEATURES
    referenced = set(transformers["numeric"]) | set(transformers["categorical"])
    assert referenced == set(benchmark.PAYSIM_FEATURE_COLUMNS)
    assert referenced.isdisjoint(benchmark.PAYSIM_FORBIDDEN_FEATURE_COLUMNS)
    assert preprocessor.remainder == "drop"

    frame = make_benchmark_like_frame(n_rows=200, fraud_rows=10)
    features, target = benchmark.split_paysim_features_target(frame)
    model_pipeline = benchmark.make_paysim_model_pipeline(
        benchmark.make_paysim_supervised_estimator(
            "Random Forest", None
        )
    )
    model_pipeline.fit(features, target)
    scores = evaluate.positive_class_scores(model_pipeline, features)
    assert scores.shape == (len(features),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    assert benchmark.get_paysim_param_grid("Logistic Regression") == (
        config.BENCHMARK_LR_PARAM_GRID
    )
    assert benchmark.get_paysim_param_grid("Decision Tree") == (
        config.BENCHMARK_DT_PARAM_GRID
    )
    assert benchmark.get_paysim_param_grid("Random Forest") == (
        config.BENCHMARK_RF_PARAM_GRID
    )
    with pytest.raises(ValueError, match="Unknown supervised model"):
        benchmark.get_paysim_param_grid("Unknown")


def test_committed_paysim_sample_is_small_and_attributed() -> None:
    """The committed PaySim sample has raw columns and a clear attribution."""
    sample = pd.read_csv(config.PAYSIM_SAMPLE_PATH)
    assert len(sample) == config.PAYSIM_SAMPLE_ROWS
    assert list(sample.columns) == benchmark.PAYSIM_ALL_COLUMNS
    assert int(sample["isFraud"].sum()) == 13
    assert config.PAYSIM_SAMPLE_PATH.stat().st_size < 2_000_000
    readme = (config.DATA_SAMPLE_DIR / "README.md").read_text(
        encoding="utf-8"
    )
    assert "paysim_sample.csv" in readme
    assert "CC BY-SA 4.0" in readme
    assert "PaySim" in readme
    assert "Lopez-Rojas" in readme


def test_demo_analysis_runs_on_committed_sample_without_writing_outputs() -> None:
    """The notebook demo-only path works on the committed PaySim sample."""
    result = benchmark.run_benchmark_analysis(
        config.PAYSIM_SAMPLE_PATH,
        sample_size=config.PAYSIM_SAMPLE_ROWS,
        save_outputs=False,
        verbose=False,
    )
    validation = result["validation_results"]
    test = result["test_results"]
    assert result["dataset_summary"]["rows"] == config.PAYSIM_SAMPLE_ROWS
    assert list(validation.columns) == evaluate.METRIC_COLUMNS
    assert list(test.columns) == evaluate.METRIC_COLUMNS
    assert len(validation) == len(test) == 17
    assert set(validation["experiment"]) == {config.EXPERIMENT_B_NAME}
    assert "Existing rule (isFlaggedFraud)" in set(validation["model"])
    assert result["frozen_selection"]["frozen_before_test"] is True


def test_full_paysim_outputs_schema_counts_and_exclusions() -> None:
    """Saved full-run outputs are complete, consistent and leakage-free."""
    summary_path = config.RESULTS_DIR / "benchmark_dataset_summary.json"
    validation_path = config.RESULTS_DIR / "benchmark_validation_results.csv"
    test_path = config.RESULTS_DIR / "benchmark_test_results.csv"
    validation_meta_path = (
        config.RESULTS_DIR / "benchmark_validation_metadata.json"
    )
    test_meta_path = config.RESULTS_DIR / "benchmark_test_metadata.json"
    hyper_path = (
        config.RESULTS_DIR / "benchmark_validation_hyperparameters.csv"
    )
    for path in (
        summary_path,
        validation_path,
        test_path,
        validation_meta_path,
        test_meta_path,
        hyper_path,
        config.BENCHMARK_THRESHOLDS_PATH,
    ):
        assert path.exists(), f"Missing benchmark output: {path}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["rows"] == 6_362_620
    assert summary["fraud_rows"] == 8_213
    assert summary["matches_expected_rows"] is True
    assert summary["matches_expected_fraud_rows"] is True
    assert summary["is_flagged_fraud_rows"] == 16
    assert summary["flagged_rows_that_are_fraud"] == 16
    assert summary["sender_history_used"] is False
    assert summary["name_orig_unique"] == 6_353_307
    assert summary["rows_with_repeated_sender"] == 18_611
    assert summary["step_min"] == 1
    assert summary["step_max"] == 743
    assert "step % 24" in summary["hour_assumption"]
    assert summary["licence"] == "CC BY-SA 4.0"
    assert "EMSS 2016" in summary["citation"]

    validation = pd.read_csv(validation_path)
    test = pd.read_csv(test_path)
    for results in (validation, test):
        assert list(results.columns) == evaluate.METRIC_COLUMNS
        assert len(results) == 17
        assert set(results["experiment"]) == {config.EXPERIMENT_B_NAME}
        assert {
            "DummyClassifier (majority)",
            "Single amount rule (amount)",
            "Existing rule (isFlaggedFraud)",
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Isolation Forest",
        }.issubset(set(results["model"]))
        assert set(results["imbalance_method"]) == {
            "not_applicable",
            "none",
            "balanced",
        }
        existing = results[results["model"] == "Existing rule (isFlaggedFraud)"]
        assert len(existing) == 1
        assert np.isnan(float(existing["pr_auc"].iloc[0]))
        assert (
            results["tn"] + results["fp"] + results["fn"] + results["tp"]
        ).nunique() == 1

    validation_meta = json.loads(
        validation_meta_path.read_text(encoding="utf-8")
    )
    test_meta = json.loads(test_meta_path.read_text(encoding="utf-8"))
    frozen = json.loads(
        config.BENCHMARK_THRESHOLDS_PATH.read_text(encoding="utf-8")
    )
    assert validation_meta["model_input_columns"] == (
        benchmark.PAYSIM_FEATURE_COLUMNS
    )
    assert test_meta["model_input_columns"] == benchmark.PAYSIM_FEATURE_COLUMNS
    for metadata in (validation_meta, test_meta):
        assert set(metadata["excluded_columns"]) == set(
            benchmark.PAYSIM_EXCLUDED_COLUMNS
        )
        assert set(metadata["model_input_columns"]).isdisjoint(
            metadata["excluded_columns"]
        )
        assert set(metadata["model_input_columns"]).isdisjoint(
            benchmark.PAYSIM_FORBIDDEN_FEATURE_COLUMNS
        )
    assert validation_meta["split"]["train_rows"] == 600_000
    assert validation_meta["split"]["validation_rows"] == 200_000
    assert validation_meta["split"]["test_rows"] == 200_000
    assert test_meta["split"]["test_rows"] == 200_000
    assert test_meta["split"]["test_fraud_rows"] == int(
        test["tp"].iloc[0] + test["fn"].iloc[0]
    )
    assert int(validation["tn"].iloc[0] + validation["fp"].iloc[0]) > 0
    assert validation_meta["sample"]["rows"] == 1_000_000
    assert validation_meta["sender_history_used"] is False
    assert validation_meta["business_rules_applied"] is False
    assert frozen["frozen_before_test"] is True
    assert frozen["model_input_columns"] == benchmark.PAYSIM_FEATURE_COLUMNS
    assert test_meta["frozen_selection"]["frozen_before_test"] is True
    assert (
        test_meta["frozen_selection"]["model_name"]
        == frozen["model_name"]
    )
    assert (
        test_meta["frozen_selection"]["threshold"] == frozen["threshold"]
    )
    assert validation_meta["near_perfect_warning"] == (
        validation_meta["max_validation_pr_auc"] > 0.98
    )
    assert test_meta["near_perfect_warning"] == (
        test_meta["max_test_pr_auc"] > 0.98
    )
    for figure in (
        "benchmark_validation_precision_recall_curves.png",
        "benchmark_test_precision_recall_curve.png",
        "benchmark_test_confusion_matrix.png",
    ):
        figure_path = config.FIGURES_DIR / figure
        assert figure_path.exists()
        assert figure_path.stat().st_size > 1_000
