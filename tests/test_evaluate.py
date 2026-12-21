"""Tests for evaluation metrics, scores and threshold helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from src import evaluate


def test_binary_metrics_known_confusion_matrix() -> None:
    """Precision, recall, F1, PR-AUC and counts match a hand-checked case."""
    y_true = [1, 1, 0, 0, 1, 0]
    scores = [0.9, 0.4, 0.8, 0.1, 0.2, 0.05]
    result = evaluate.binary_metrics(y_true, scores, 0.5)

    assert result["tn"] == 2
    assert result["fp"] == 1
    assert result["fn"] == 2
    assert result["tp"] == 1
    assert np.isclose(result["precision"], 0.5)
    assert np.isclose(result["recall"], 1.0 / 3.0)
    assert np.isclose(result["f1"], 0.4)
    assert np.isclose(
        result["pr_auc"], average_precision_score(y_true, scores)
    )


def test_binary_metrics_constant_scores_and_no_alerts() -> None:
    """A constant zero score predicts no fraud and PR-AUC is prevalence."""
    y_true = [0] * 98 + [1] * 2
    scores = np.zeros(100)
    result = evaluate.binary_metrics(y_true, scores, 0.5)

    assert result["tn"] == 98
    assert result["fp"] == 0
    assert result["fn"] == 2
    assert result["tp"] == 0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert np.isclose(result["pr_auc"], 0.02)


def test_tune_threshold_max_f1_picks_best_threshold() -> None:
    """Threshold tuning picks the score that gives perfect F1 in this case."""
    y_true = [1, 1, 0, 0]
    scores = [0.9, 0.4, 0.3, 0.1]
    threshold = evaluate.tune_threshold_max_f1(y_true, scores)
    assert np.isclose(threshold, 0.4)
    metrics = evaluate.binary_metrics(y_true, scores, threshold)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["f1"] == 1.0


def test_tune_threshold_constant_scores_returns_default() -> None:
    """A constant score cannot be tuned, so the configured default is returned."""
    threshold = evaluate.tune_threshold_max_f1([0, 1, 0, 1], [0.0, 0.0, 0.0, 0.0])
    assert threshold == 0.5


def test_make_result_row_and_frame_columns() -> None:
    """Result rows use the exact standard columns and ordered DataFrame."""
    row = evaluate.make_result_row(
        experiment="A",
        model="Example",
        imbalance_method="none",
        threshold=0.15,
        y_true=[1, 0, 1, 0],
        scores=[0.9, 0.2, 0.1, 0.05],
    )
    assert list(row.keys()) == evaluate.METRIC_COLUMNS
    assert row["experiment"] == "A"
    assert row["model"] == "Example"
    assert row["threshold"] == 0.15
    assert row["tp"] == 1
    assert row["fp"] == 1
    assert row["fn"] == 1
    assert row["tn"] == 1

    frame = evaluate.results_frame([row])
    assert list(frame.columns) == evaluate.METRIC_COLUMNS
    assert len(frame) == 1


def test_binary_metrics_from_predictions_hard_flags() -> None:
    """Hard 0/1 decisions give precision, recall, F1 and counts without PR-AUC."""
    metrics = evaluate.binary_metrics_from_predictions(
        [1, 1, 0, 0, 1, 0], [1, 0, 1, 0, 1, 0]
    )
    assert metrics["tp"] == 2
    assert metrics["fn"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 2
    assert np.isclose(metrics["precision"], 2.0 / 3.0)
    assert np.isclose(metrics["recall"], 2.0 / 3.0)
    assert np.isclose(metrics["f1"], 2.0 / 3.0)
    assert "pr_auc" not in metrics


def test_make_hard_result_row_rules_only_has_blank_pr_auc() -> None:
    """Hard-prediction rows keep text thresholds and allow NaN PR-AUC."""
    row = evaluate.make_hard_result_row(
        experiment="A",
        model="Rules only",
        imbalance_method="not_applicable",
        threshold="n/a",
        y_true=[1, 1, 0, 0],
        predictions=[1, 0, 1, 0],
    )
    assert list(row.keys()) == evaluate.METRIC_COLUMNS
    assert row["threshold"] == "n/a"
    assert np.isnan(row["pr_auc"])
    assert row["tp"] == 1
    assert row["fn"] == 1
    assert row["fp"] == 1
    assert row["tn"] == 1

    numeric_row = evaluate.make_hard_result_row(
        experiment="A",
        model="Model + rules",
        imbalance_method="none",
        threshold=0.25,
        y_true=[1, 0],
        predictions=[1, 0],
        pr_auc=0.87654,
    )
    assert numeric_row["threshold"] == 0.25
    assert numeric_row["pr_auc"] == 0.8765


def test_precision_recall_points_returns_curve() -> None:
    """PR curve points are returned as arrays ending at recall zero."""
    precision, recall = evaluate.precision_recall_points(
        [1, 1, 0, 0], [0.9, 0.4, 0.3, 0.1]
    )
    assert isinstance(precision, np.ndarray)
    assert isinstance(recall, np.ndarray)
    assert len(precision) == len(recall)
    assert len(precision) >= 2
    assert recall.max() == 1.0
    assert recall.min() == 0.0
    assert precision[-1] == 1.0
