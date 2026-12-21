"""Evaluation metrics, score extraction and threshold tuning helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src import config

METRIC_COLUMNS = [
    "experiment",
    "model",
    "imbalance_method",
    "threshold",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "tn",
    "fp",
    "fn",
    "tp",
]


def positive_class_scores(fitted_pipeline: Any, features: pd.DataFrame) -> np.ndarray:
    """Return a higher-is-more-suspicious score for each row.

    Classifiers use the predicted probability of the positive (fraud) class.
    Isolation Forest uses ``-score_samples`` as required by the specification.
    """
    model = fitted_pipeline.named_steps["model"]
    if hasattr(model, "predict_proba"):
        probabilities = fitted_pipeline.predict_proba(features)
        classes = list(fitted_pipeline.classes_)
        if 1 not in classes:
            raise ValueError("Fitted classifier does not contain positive class 1")
        positive_index = classes.index(1)
        return np.asarray(probabilities[:, positive_index], dtype=float)
    if hasattr(model, "score_samples"):
        preprocessor = fitted_pipeline.named_steps["preprocess"]
        transformed = preprocessor.transform(features)
        return -np.asarray(model.score_samples(transformed), dtype=float)
    if hasattr(model, "decision_function"):
        scores = fitted_pipeline.decision_function(features)
        return np.asarray(scores, dtype=float)
    raise TypeError(
        "Fitted pipeline must support predict_proba, score_samples or decision_function"
    )


def binary_metrics_from_predictions(
    y_true: Any, predictions: Any
) -> dict[str, float | int]:
    """Compute precision, recall, F1 and confusion counts for hard 0/1 flags."""
    y = np.asarray(y_true, dtype=int)
    flagged = np.asarray(predictions, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()

    tp_float = float(tp)
    fp_float = float(fp)
    fn_float = float(fn)
    precision = tp_float / (tp_float + fp_float) if tp_float + fp_float else 0.0
    recall = tp_float / (tp_float + fn_float) if tp_float + fn_float else 0.0
    if precision + recall:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def binary_metrics(
    y_true: Any, scores: Any, threshold: float
) -> dict[str, float | int]:
    """Compute fraud-class precision, recall, F1, PR-AUC and confusion counts."""
    y = np.asarray(y_true, dtype=int)
    raw_scores = np.asarray(scores, dtype=float)
    predictions = (raw_scores >= threshold).astype(int)
    metrics = binary_metrics_from_predictions(y, predictions)

    if np.unique(y).size < 2:
        pr_auc = float("nan")
    elif np.unique(raw_scores).size <= 1:
        pr_auc = float(y.mean())
    else:
        pr_auc = float(average_precision_score(y, raw_scores))
    metrics["pr_auc"] = pr_auc
    return metrics


def tune_threshold_max_f1(y_true: Any, scores: Any) -> float:
    """Choose the threshold that maximises F1 on the given scores.

    Ties are broken in favour of the highest threshold, which raises fewer
    alerts. A constant score has no useful threshold, so the configured
    default is returned.
    """
    y = np.asarray(y_true, dtype=int)
    raw_scores = np.asarray(scores, dtype=float)
    if np.unique(raw_scores).size <= 1:
        return float(config.DEFAULT_THRESHOLD)

    precision, recall, thresholds = precision_recall_curve(y, raw_scores)
    if len(thresholds) == 0:
        return float(config.DEFAULT_THRESHOLD)

    # The last point of precision/recall corresponds to predicting no
    # positives, so it is excluded from the threshold table.
    p = precision[:-1]
    r = recall[:-1]
    denominator = p + r
    f1 = np.divide(
        2.0 * p * r,
        denominator,
        out=np.zeros_like(p),
        where=denominator > 0,
    )
    best_index = int(np.argmax(f1))
    tied = np.flatnonzero(np.isclose(f1, f1[best_index]))
    # thresholds are ascending; the highest tied threshold produces fewer alerts.
    return float(thresholds[int(tied[-1])])


def make_result_row(
    experiment: str,
    model: str,
    imbalance_method: str,
    threshold: float,
    y_true: Any,
    scores: Any,
) -> dict[str, Any]:
    """Build one row of the standard results table at a fixed threshold."""
    metrics = binary_metrics(y_true, scores, threshold)
    return {
        "experiment": experiment,
        "model": model,
        "imbalance_method": imbalance_method,
        "threshold": round(float(threshold), config.THRESHOLD_DECIMALS),
        "precision": round(float(metrics["precision"]), config.METRIC_DECIMALS),
        "recall": round(float(metrics["recall"]), config.METRIC_DECIMALS),
        "f1": round(float(metrics["f1"]), config.METRIC_DECIMALS),
        "pr_auc": round(float(metrics["pr_auc"]), config.METRIC_DECIMALS),
        "tn": int(metrics["tn"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        "tp": int(metrics["tp"]),
    }


def results_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return result rows as a DataFrame with the standard columns in order."""
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def _format_threshold_value(threshold: Any) -> Any:
    """Round numeric thresholds; keep descriptive text thresholds unchanged."""
    if isinstance(threshold, (int, float, np.integer, np.floating)):
        return round(float(threshold), config.THRESHOLD_DECIMALS)
    return threshold


def make_hard_result_row(
    experiment: str,
    model: str,
    imbalance_method: str,
    threshold: Any,
    y_true: Any,
    predictions: Any,
    pr_auc: float = float("nan"),
) -> dict[str, Any]:
    """Build one results row from hard 0/1 predictions (Review/Block = 1).

    Used for rules-only and combined model+rules rows. PR-AUC is left as NaN
    for rules only because deterministic rules have no ranking score.
    """
    metrics = binary_metrics_from_predictions(y_true, predictions)
    rounded_pr_auc = (
        float("nan") if pd.isna(pr_auc) else round(float(pr_auc), config.METRIC_DECIMALS)
    )
    return {
        "experiment": experiment,
        "model": model,
        "imbalance_method": imbalance_method,
        "threshold": _format_threshold_value(threshold),
        "precision": round(float(metrics["precision"]), config.METRIC_DECIMALS),
        "recall": round(float(metrics["recall"]), config.METRIC_DECIMALS),
        "f1": round(float(metrics["f1"]), config.METRIC_DECIMALS),
        "pr_auc": rounded_pr_auc,
        "tn": int(metrics["tn"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        "tp": int(metrics["tp"]),
    }


def precision_recall_points(
    y_true: Any, scores: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Return precision and recall arrays for a precision-recall curve."""
    y = np.asarray(y_true, dtype=int)
    raw_scores = np.asarray(scores, dtype=float)
    precision, recall, _ = precision_recall_curve(y, raw_scores)
    return precision, recall
