"""Tests for decision logic, cost table, threshold search and frozen outputs."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import config, decision, evaluate


def test_model_decision_codes_threshold_boundaries() -> None:
    """Scores at or above a threshold receive that threshold's severity code."""
    scores = [0.0, 0.19, 0.2, 0.5, 0.79, 0.8, 1.0]
    codes = decision.model_decision_codes(scores, t_review=0.2, t_block=0.8)
    assert codes.tolist() == [0, 0, 1, 1, 1, 2, 2]
    with pytest.raises(ValueError, match="t_block"):
        decision.model_decision_codes(scores, t_review=0.5, t_block=0.5)


def test_combine_decision_codes_rules_can_only_escalate() -> None:
    """Final code is the more severe of model and rule codes."""
    model_codes = np.array([0, 2, 1, 0, 1], dtype=np.int8)
    rule_codes = np.array([1, 0, 2, 0, 1], dtype=np.int8)
    combined = decision.combine_decision_codes(model_codes, rule_codes)
    assert combined.tolist() == [1, 2, 2, 0, 1]
    with pytest.raises(ValueError, match="same shape"):
        decision.combine_decision_codes([0, 1], [0])


def test_decision_costs_match_cost_table_for_every_outcome() -> None:
    """Every fraud/legitimate x Approve/Review/Block cell matches the table."""
    y_true = [1, 1, 1, 0, 0, 0]
    amounts = [1_000.0, 2_000.0, 500.0, 10.0, 20.0, 30.0]
    codes = [0, 1, 2, 0, 1, 2]
    costs = decision.decision_costs(y_true, amounts, codes)
    np.testing.assert_allclose(costs, [1_000.0, 100.0, 0.0, 0.0, 100.0, 500.0])
    assert decision.total_decision_cost(y_true, amounts, codes) == 1_700.0

    adjusted = decision.decision_costs(
        y_true,
        amounts,
        codes,
        cost_fraud_review=50.0,
        cost_legit_review=50.0,
        cost_legit_block=700.0,
    )
    np.testing.assert_allclose(adjusted, [1_000.0, 50.0, 0.0, 0.0, 50.0, 700.0])


def test_decision_cost_validation_errors() -> None:
    """Invalid codes or mismatched lengths fail clearly."""
    with pytest.raises(ValueError, match="same length"):
        decision.decision_costs([1, 0], [100.0], [0, 1])
    with pytest.raises(ValueError, match="Decision codes"):
        decision.decision_costs([1, 0], [100.0, 50.0], [0, 3])


def test_decision_summary_counts_rates_and_metrics() -> None:
    """Counts, rates and flagged metrics match a hand-checked example."""
    summary = decision.decision_summary(
        [1, 1, 0, 0],
        [1_000.0, 2_000.0, 500.0, 700.0],
        [2, 1, 2, 0],
    )
    assert summary["total_cost_pkr"] == 600.0
    assert summary["approve_count"] == 1
    assert summary["review_count"] == 1
    assert summary["block_count"] == 2
    assert summary["review_rate"] == 0.25
    assert summary["block_rate"] == 0.5
    assert summary["flagged_rate"] == 0.75
    assert summary["fraud_approved"] == 0
    assert summary["fraud_reviewed"] == 1
    assert summary["fraud_blocked"] == 1
    assert summary["legit_approved"] == 1
    assert summary["legit_reviewed"] == 0
    assert summary["legit_blocked"] == 1
    assert summary["precision"] == round(2.0 / 3.0, 4)
    assert summary["recall"] == 1.0
    assert summary["f1"] == round(0.8, 4)


def test_search_thresholds_finds_zero_cost_and_breaks_ties_deterministically() -> None:
    """Explicit grid search checks all t_review < t_block pairs and tie-breaks."""
    y_true = [1, 1, 0, 0]
    amounts = [1_000.0, 2_000.0, 500.0, 700.0]
    scores = [0.9, 0.4, 0.3, 0.1]
    small_grid = np.array([0.0, 0.2, 0.35, 0.5])

    result = decision.search_decision_thresholds(
        y_true, amounts, scores, threshold_grid=small_grid
    )
    assert result["uses_rules"] is False
    assert result["total_cost_pkr"] == 100.0
    # (0.2, 0.35) and (0.35, 0.5) both cost 100; the latter flags fewer rows.
    assert result["t_review"] == 0.35
    assert result["t_block"] == 0.5
    assert result["block_count"] == 1
    assert result["review_count"] == 1
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0

    separable = decision.search_decision_thresholds(
        y_true,
        amounts,
        scores,
        threshold_grid=np.array([0.0, 0.31, 0.32, 0.5]),
    )
    assert separable["total_cost_pkr"] == 0.0
    assert separable["block_count"] == 2
    assert separable["review_count"] == 0


def test_search_thresholds_with_rules_can_only_escalate_cost() -> None:
    """Rule codes are combined with model decisions during the cost search."""
    y_true = [1, 1, 0, 0]
    amounts = [1_000.0, 2_000.0, 500.0, 700.0]
    scores = [0.9, 0.4, 0.3, 0.1]
    small_grid = np.array([0.0, 0.2, 0.35, 0.5])
    rule_codes = [0, 1, 2, 0]

    result = decision.search_decision_thresholds(
        y_true,
        amounts,
        scores,
        rule_codes=rule_codes,
        threshold_grid=small_grid,
    )
    assert result["uses_rules"] is True
    assert result["t_review"] == 0.2
    assert result["t_block"] == 0.35
    assert result["total_cost_pkr"] == 500.0
    assert result["block_count"] == 3
    assert result["review_count"] == 0
    assert result["legit_blocked"] == 1


def test_review_cost_sensitivity_reoptimises_thresholds() -> None:
    """Sensitivity output reports one re-optimised row for each review cost."""
    y_true = np.array([1, 1, 0, 0])
    amounts = np.array([1_000.0, 2_000.0, 500.0, 700.0])
    scores = np.array([0.9, 0.4, 0.3, 0.1])
    rule_codes = np.array([0, 1, 0, 0])
    sensitivity = decision.build_review_cost_sensitivity(
        y_true,
        amounts,
        scores,
        rule_codes,
        review_costs=[50.0, 100.0, 200.0],
    )
    assert len(sensitivity) == 3
    assert sensitivity["review_cost_pkr"].tolist() == [50.0, 100.0, 200.0]
    assert {"t_review", "t_block", "total_cost_pkr", "review_rate", "block_rate"} <= set(
        sensitivity.columns
    )
    base_row = sensitivity[sensitivity["review_cost_pkr"] == 100.0].iloc[0]
    direct = decision.search_decision_thresholds(
        y_true, amounts, scores, rule_codes=rule_codes
    )
    assert base_row["t_review"] == direct["t_review"]
    assert base_row["t_block"] == direct["t_block"]
    assert base_row["total_cost_pkr"] == direct["total_cost_pkr"]


def test_system_comparison_rows_and_costs() -> None:
    """Comparison has approve-all, rules-only, model-only and model+rules rows."""
    y_true = [1, 1, 0, 0]
    amounts = [1_000.0, 2_000.0, 500.0, 700.0]
    scores = [0.9, 0.4, 0.3, 0.1]
    rule_codes = [0, 1, 2, 0]
    thresholds = {"t_review": 0.2, "t_block": 0.5}
    comparison = decision.build_system_comparison(
        y_true, amounts, scores, rule_codes, thresholds, thresholds
    )
    assert comparison["system"].tolist() == config.DECISION_SYSTEMS
    by_system = comparison.set_index("system")
    assert by_system.loc["Approve everything", "total_cost_pkr"] == 3_000.0
    assert by_system.loc["Rules only", "total_cost_pkr"] == 1_600.0
    assert by_system.loc["Model only", "total_cost_pkr"] == 200.0
    assert by_system.loc["Model + rules", "total_cost_pkr"] == 600.0
    assert by_system.loc["Rules only", "review_count"] == 1
    assert by_system.loc["Rules only", "block_count"] == 1
    assert by_system.loc["Model + rules", "review_rate"] == 0.25
    assert by_system.loc["Model + rules", "block_rate"] == 0.5
    assert by_system.loc["Model + rules", "precision_flagged"] == round(2.0 / 3.0, 4)


def test_clean_hyperparameters_strips_model_prefix() -> None:
    """GridSearchCV parameter keys become estimator constructor keys."""
    cleaned = decision.clean_hyperparameters(
        {"model__max_depth": None, "model__n_estimators": 100}
    )
    assert cleaned == {"max_depth": None, "n_estimators": 100}


def test_frozen_artifacts_and_final_results_tables() -> None:
    """Saved frozen thresholds and test results table are valid and traceable."""
    assert config.FINAL_MODEL_PATH.exists()
    assert config.FINAL_MODEL_PATH.stat().st_size > 0
    assert config.DECISION_THRESHOLDS_PATH.exists()
    with open(config.DECISION_THRESHOLDS_PATH, encoding="utf-8") as handle:
        frozen = json.load(handle)
    assert frozen["frozen_before_test"] is True
    assert frozen["model_name"] == config.FINAL_MODEL_NAME
    assert frozen["t_review"] < frozen["t_block"]
    assert frozen["t_review"] >= config.DECISION_THRESHOLD_MIN
    assert frozen["t_block"] <= config.DECISION_THRESHOLD_MAX

    results_path = config.RESULTS_DIR / "test_results.csv"
    assert results_path.exists()
    results = pd.read_csv(results_path)
    assert list(results.columns) == evaluate.METRIC_COLUMNS
    assert len(results) == 18
    models = results["model"].tolist()
    assert "Rules only" in models
    assert any(name.startswith("Model + rules") for name in models)
    assert results["tp"].sum() >= 0
    for _, row in results.iterrows():
        assert int(row["tn"] + row["fp"] + row["fn"] + row["tp"]) == 6_000
        assert int(row["tp"] + row["fn"]) == 120
    rules_row = results[results["model"] == "Rules only"].iloc[0]
    assert pd.isna(rules_row["pr_auc"])
    combined_row = results[
        results["model"].str.startswith("Model + rules")
    ].iloc[0]
    assert not pd.isna(combined_row["pr_auc"])
    assert combined_row["recall"] >= 0.9
    assert config.RESULTS_DIR.joinpath("test_decision_comparison.csv").exists()
    assert config.RESULTS_DIR.joinpath("validation_decision_comparison.csv").exists()
    assert config.RESULTS_DIR.joinpath("review_cost_sensitivity.csv").exists()
