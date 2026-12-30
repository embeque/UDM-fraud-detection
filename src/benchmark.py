"""Experiment B: repeat the fraud pipeline on the public PaySim dataset.

PaySim is simulated data and is used only as a benchmark. The four balance
columns (``oldbalanceOrg``, ``newbalanceOrig``, ``oldbalanceDest``,
``newbalanceDest``) and the provider flag ``isFlaggedFraud`` are never model
features. ``nameOrig`` and ``nameDest`` are also never model features; they are
used only to build causal destination history on the full file before the
seeded stratified sample is drawn. The step column is interpreted as an hour
index with ``hour = step % 24`` (stated assumption).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config, evaluate, pipeline

PAYSIM_ALL_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]
PAYSIM_WORKING_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud",
    "isFlaggedFraud",
]
PAYSIM_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}
PAYSIM_WORKING_DTYPES = {
    column: PAYSIM_DTYPES[column] for column in PAYSIM_WORKING_COLUMNS
}
PAYSIM_EXCLUDED_COLUMNS = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
    "nameOrig",
    "nameDest",
]
PAYSIM_FORBIDDEN_FEATURE_COLUMNS = set(PAYSIM_EXCLUDED_COLUMNS) | {
    "step",
    "isFraud",
    "is_fraud",
    "existing_rule_flag",
}
PAYSIM_FEATURE_COLUMNS = [
    "type",
    "amount",
    "log_amount",
    "hour",
    "dest_is_merchant",
    "dest_prior_txn_count",
    "dest_prior_amount_sum",
    "amount_to_dest_prior_mean",
]
PAYSIM_NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "hour",
    "dest_is_merchant",
    "dest_prior_txn_count",
    "dest_prior_amount_sum",
    "amount_to_dest_prior_mean",
]
PAYSIM_CATEGORICAL_FEATURES = ["type"]
TARGET_COLUMN = "is_fraud"
EXISTING_RULE_COLUMN = "existing_rule_flag"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the PaySim benchmark."""
    parser = argparse.ArgumentParser(
        description="Run the PaySim benchmark experiment (Experiment B)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=config.PAYSIM_DEFAULT_INPUT,
        help="Path to the PaySim CSV file.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=config.PAYSIM_SAMPLE_SIZE,
        help="Seeded stratified sample size drawn after computing history.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help="Directory for benchmark result tables and metadata.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=config.FIGURES_DIR,
        help="Directory for benchmark plots.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=config.MODELS_DIR,
        help="Directory for the frozen benchmark selection JSON.",
    )
    return parser.parse_args(argv)


def read_paysim_header(path: Path) -> list[str]:
    """Read only the header of a PaySim CSV and fail clearly if it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"PaySim file not found: {path}. Download PaySim (CC BY-SA 4.0, "
            "Kaggle ealaxi/paysim1) and place it at data/raw/paysim.csv or pass "
            "--input."
        )
    return list(pd.read_csv(path, nrows=0).columns)


def validate_paysim_columns(columns: list[str]) -> None:
    """Raise a clear error when any expected PaySim CSV column is absent."""
    missing = [column for column in PAYSIM_ALL_COLUMNS if column not in columns]
    if missing:
        raise ValueError(
            "PaySim CSV is missing required columns: " + ", ".join(missing)
        )


def load_paysim_dataset(path: Path) -> pd.DataFrame:
    """Load the PaySim CSV with explicit dtypes.

    The full header is validated against the known schema, but only the
    working columns are read. In particular the four balance columns are never
    loaded into the working frame.
    """
    path = Path(path)
    validate_paysim_columns(read_paysim_header(path))
    frame = pd.read_csv(
        path,
        usecols=PAYSIM_WORKING_COLUMNS,
        dtype=PAYSIM_WORKING_DTYPES,
    )
    if frame.empty:
        raise ValueError("PaySim CSV has no data rows")
    return frame


def summarize_paysim_dataset(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Compute and return verifiable facts about the full PaySim dataset."""
    rows = int(len(raw_df))
    fraud_rows = int(raw_df["isFraud"].sum())
    flagged_rows = int(raw_df["isFlaggedFraud"].sum())
    flagged_fraud = int(
        ((raw_df["isFlaggedFraud"] == 1) & (raw_df["isFraud"] == 1)).sum()
    )

    sender_counts = raw_df["nameOrig"].value_counts()
    repeated_senders = sender_counts[sender_counts > 1]
    rows_with_repeated_sender = int(
        raw_df["nameOrig"].isin(repeated_senders.index).sum()
    )

    return {
        "dataset": "PaySim (simulated mobile money transactions)",
        "licence": config.PAYSIM_LICENCE,
        "source": config.PAYSIM_SOURCE,
        "citation": config.PAYSIM_CITATION,
        "expected_rows": config.PAYSIM_EXPECTED_ROWS,
        "expected_fraud_rows": config.PAYSIM_EXPECTED_FRAUD_ROWS,
        "rows": rows,
        "matches_expected_rows": bool(rows == config.PAYSIM_EXPECTED_ROWS),
        "fraud_rows": fraud_rows,
        "matches_expected_fraud_rows": bool(
            fraud_rows == config.PAYSIM_EXPECTED_FRAUD_ROWS
        ),
        "fraud_rate": round(float(raw_df["isFraud"].mean()), 6),
        "type_counts": {
            str(key): int(value)
            for key, value in raw_df["type"].value_counts().items()
        },
        "fraud_by_type": {
            str(key): int(value)
            for key, value in raw_df.loc[
                raw_df["isFraud"] == 1, "type"
            ].value_counts().items()
        },
        "step_min": int(raw_df["step"].min()),
        "step_max": int(raw_df["step"].max()),
        "unique_steps": int(raw_df["step"].nunique()),
        "hour_assumption": (
            "hour = step % 24: the PaySim step column is treated as an hour "
            "index, so each step is one hour modulo one day"
        ),
        "is_flagged_fraud_rows": flagged_rows,
        "flagged_rows_that_are_fraud": flagged_fraud,
        "flagged_precision": (
            round(flagged_fraud / flagged_rows, 4) if flagged_rows else None
        ),
        "name_orig_unique": int(sender_counts.size),
        "repeated_senders": int(repeated_senders.size),
        "repeated_sender_share": round(
            float(repeated_senders.size / sender_counts.size), 6
        ),
        "rows_with_repeated_sender": rows_with_repeated_sender,
        "rows_with_repeated_sender_share": round(
            float(rows_with_repeated_sender / rows), 6
        ),
        "sender_history_used": False,
        "sender_history_reason": (
            "Only a tiny share of rows share a nameOrig value, so sender "
            "history was checked and not used; destination history is used."
        ),
        "missing_values_in_working_columns": {
            str(key): int(value)
            for key, value in raw_df.isna().sum().items()
            if int(value) > 0
        },
        "amount_min": float(raw_df["amount"].min()),
        "amount_max": float(raw_df["amount"].max()),
        "non_positive_amount_rows": int((raw_df["amount"] <= 0).sum()),
        "excluded_columns": list(PAYSIM_EXCLUDED_COLUMNS),
    }


def assert_excluded_columns_absent(columns: Any) -> None:
    """Raise if a forbidden PaySim column appears in model feature columns."""
    forbidden = sorted(
        PAYSIM_FORBIDDEN_FEATURE_COLUMNS.intersection(set(columns))
    )
    if forbidden:
        raise ValueError(
            "Forbidden PaySim columns present in model features: "
            + ", ".join(forbidden)
        )


def compute_paysim_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build the eight PaySim features with strictly causal destination history.

    Destination history uses only transactions with the same ``nameDest`` and
    a strictly earlier ``step``. Rows in the same step do not see each other.
    Labels, excluded balance columns and sender history are never read.
    """
    required = ["step", "type", "amount", "nameDest"]
    missing = [column for column in required if column not in raw_df.columns]
    if missing:
        raise ValueError(
            "Missing columns required for PaySim features: " + ", ".join(missing)
        )
    n_rows = len(raw_df)
    if n_rows == 0:
        return pd.DataFrame(columns=PAYSIM_FEATURE_COLUMNS, index=raw_df.index)

    steps = raw_df["step"].to_numpy(dtype=np.int32)
    amounts = raw_df["amount"].to_numpy(dtype=np.float64)
    dest_codes, dest_uniques = pd.factorize(raw_df["nameDest"], sort=False)
    dest_codes = dest_codes.astype(np.int32)
    del dest_uniques

    work = pd.DataFrame(
        {"dest_code": dest_codes, "step": steps, "amount": amounts}
    )
    grouped = work.groupby(
        ["dest_code", "step"], observed=True, sort=True
    )["amount"].agg(["count", "sum"])
    by_dest = grouped.groupby(level=0, observed=True)
    prior_count = (by_dest["count"].cumsum() - grouped["count"]).astype(
        np.int64
    )
    prior_sum = (by_dest["sum"].cumsum() - grouped["sum"]).astype(np.float64)
    prior = pd.DataFrame(
        {
            "dest_code": grouped.index.get_level_values("dest_code").astype(
                np.int32
            ),
            "step": grouped.index.get_level_values("step").astype(np.int32),
            "dest_prior_txn_count": prior_count.to_numpy(),
            "dest_prior_amount_sum": prior_sum.to_numpy(),
        }
    )
    position = pd.DataFrame(
        {
            "_position": np.arange(n_rows, dtype=np.int64),
            "dest_code": dest_codes,
            "step": steps,
        }
    )
    merged = position.merge(
        prior, on=["dest_code", "step"], how="left", sort=False
    ).sort_values("_position", kind="mergesort")
    counts = (
        merged["dest_prior_txn_count"].fillna(0).to_numpy(dtype=np.int64)
    )
    sums = (
        merged["dest_prior_amount_sum"].fillna(0).to_numpy(dtype=np.float64)
    )

    prior_mean = np.full(n_rows, np.nan, dtype=np.float64)
    has_prior = counts > 0
    prior_mean[has_prior] = sums[has_prior] / counts[has_prior]
    amount_ratio = np.full(n_rows, np.nan, dtype=np.float64)
    valid_mean = has_prior & (prior_mean > 0)
    amount_ratio[valid_mean] = amounts[valid_mean] / prior_mean[valid_mean]
    log_amount = np.log1p(np.maximum(amounts, 0.0))
    hour = (steps % config.PAYSIM_HOUR_MODULO).astype(np.int32)
    is_merchant = (
        raw_df["nameDest"]
        .str.startswith(config.PAYSIM_MERCHANT_PREFIX)
        .fillna(False)
        .to_numpy(dtype=bool)
        .astype(np.int8)
    )

    features = pd.DataFrame(
        {
            "type": raw_df["type"].to_numpy(),
            "amount": amounts,
            "log_amount": log_amount,
            "hour": hour,
            "dest_is_merchant": is_merchant,
            "dest_prior_txn_count": counts,
            "dest_prior_amount_sum": sums,
            "amount_to_dest_prior_mean": amount_ratio,
        },
        index=raw_df.index,
    )
    assert_excluded_columns_absent(features.columns)
    return features


def build_benchmark_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return model features plus the label and existing-rule metadata."""
    required = [
        "step",
        "type",
        "amount",
        "nameDest",
        "isFraud",
        "isFlaggedFraud",
    ]
    missing = [column for column in required if column not in raw_df.columns]
    if missing:
        raise ValueError(
            "Missing columns required for the benchmark frame: "
            + ", ".join(missing)
        )
    features = compute_paysim_features(raw_df)
    labels = pd.DataFrame(
        {
            TARGET_COLUMN: raw_df["isFraud"].astype(int).to_numpy(),
            EXISTING_RULE_COLUMN: raw_df["isFlaggedFraud"]
            .astype(int)
            .to_numpy(),
        },
        index=raw_df.index,
    )
    frame = pd.concat([features, labels], axis=1)
    assert_excluded_columns_absent(PAYSIM_FEATURE_COLUMNS)
    return frame


def take_stratified_sample(
    frame: pd.DataFrame,
    sample_size: int,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Take a seeded stratified sample after history has been computed."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Frame must contain {TARGET_COLUMN} for sampling")
    if frame.empty:
        raise ValueError("Cannot sample an empty frame")
    if sample_size >= len(frame):
        return frame.reset_index(drop=True)

    row_indices = np.arange(len(frame), dtype=np.int64)
    selected, _unused = train_test_split(
        row_indices,
        train_size=int(sample_size),
        stratify=frame[TARGET_COLUMN].to_numpy(dtype=int),
        random_state=seed,
    )
    selected = np.sort(selected)
    return frame.iloc[selected].reset_index(drop=True)


def split_paysim_features_target(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the PaySim model matrix (allowed columns only) and target."""
    assert_excluded_columns_absent(PAYSIM_FEATURE_COLUMNS)
    features = frame[PAYSIM_FEATURE_COLUMNS].copy()
    features["type"] = features["type"].astype(object)
    target = frame[TARGET_COLUMN].astype(int).copy()
    return features, target


def make_paysim_preprocessor() -> ColumnTransformer:
    """Create the PaySim preprocessing ColumnTransformer.

    Numeric features are median-imputed and scaled; ``type`` is most-frequent
    imputed and one-hot encoded. Every statistic is learned on training data.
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
            ("numeric", numeric_pipeline, PAYSIM_NUMERIC_FEATURES),
            (
                "categorical",
                categorical_pipeline,
                PAYSIM_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def make_paysim_model_pipeline(estimator: Any) -> Pipeline:
    """Attach the PaySim preprocessing pipeline to an estimator."""
    return Pipeline(
        [
            ("preprocess", make_paysim_preprocessor()),
            ("model", estimator),
        ]
    )


def make_paysim_supervised_estimator(
    model_name: str, class_weight: str | None
) -> Any:
    """Create a PaySim supervised estimator and set benchmark runtime options."""
    estimator = pipeline.make_supervised_estimator(model_name, class_weight)
    if model_name == "Random Forest":
        estimator.set_params(n_jobs=config.BENCHMARK_RF_N_JOBS)
    return estimator


def get_paysim_param_grid(model_name: str) -> dict[str, list[Any]]:
    """Return a small PaySim hyperparameter grid for a supervised model."""
    grids: dict[str, dict[str, list[Any]]] = {
        "Logistic Regression": config.BENCHMARK_LR_PARAM_GRID,
        "Decision Tree": config.BENCHMARK_DT_PARAM_GRID,
        "Random Forest": config.BENCHMARK_RF_PARAM_GRID,
    }
    if model_name not in grids:
        raise ValueError(f"Unknown supervised model: {model_name}")
    return {
        parameter: list(values)
        for parameter, values in grids[model_name].items()
    }


def make_paysim_isolation_pipeline() -> Pipeline:
    """Return the label-free Isolation Forest pipeline for PaySim."""
    estimator = IsolationForest(
        n_estimators=config.ISOLATION_FOREST_N_ESTIMATORS,
        max_samples=config.ISOLATION_FOREST_MAX_SAMPLES,
        contamination=config.ISOLATION_FOREST_CONTAMINATION,
        random_state=config.SEED,
        n_jobs=config.BENCHMARK_ISOLATION_FOREST_N_JOBS,
    )
    return make_paysim_model_pipeline(estimator)


def fit_dummy_baseline(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit and score the majority-class DummyClassifier baseline."""
    dummy_pipeline = make_paysim_model_pipeline(
        pipeline.make_dummy_estimator()
    )
    dummy_pipeline.fit(train_features, train_target)
    validation_scores = evaluate.positive_class_scores(
        dummy_pipeline, validation_features
    )
    row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_B_NAME,
        model="DummyClassifier (majority)",
        imbalance_method="not_applicable",
        threshold=config.DEFAULT_THRESHOLD,
        y_true=validation_target,
        scores=validation_scores,
    )
    return row, validation_scores


def fit_single_amount_rule(
    train_frame: pd.DataFrame, validation_frame: pd.DataFrame
) -> tuple[float, dict[str, Any], np.ndarray]:
    """Fit the single amount threshold rule on the training split."""
    feature = config.PAYSIM_RULE_BASELINE_FEATURE
    train_target = train_frame[TARGET_COLUMN].astype(int)
    validation_target = validation_frame[TARGET_COLUMN].astype(int)
    train_scores = train_frame[feature].astype(float).to_numpy()
    validation_scores = validation_frame[feature].astype(float).to_numpy()
    threshold = evaluate.tune_threshold_max_f1(train_target, train_scores)
    row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_B_NAME,
        model=f"Single amount rule ({feature})",
        imbalance_method="not_applicable",
        threshold=threshold,
        y_true=validation_target,
        scores=validation_scores,
    )
    return threshold, row, validation_scores


def existing_rule_result_row(
    frame: pd.DataFrame, experiment: str
) -> dict[str, Any]:
    """Build the existing isFlaggedFraud rule baseline row (no ranking score)."""
    predictions = frame[EXISTING_RULE_COLUMN].astype(int).to_numpy()
    return evaluate.make_hard_result_row(
        experiment=experiment,
        model="Existing rule (isFlaggedFraud)",
        imbalance_method="not_applicable",
        threshold="flagged==1",
        y_true=frame[TARGET_COLUMN].astype(int),
        predictions=predictions,
        pr_auc=float("nan"),
    )


def run_supervised_model(
    model_name: str,
    class_weight: str | None,
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    np.ndarray,
    float,
    Pipeline,
    dict[str, Any],
]:
    """Tune one supervised model on training data and score validation data."""
    imbalance_label = "none" if class_weight is None else str(class_weight)
    estimator = make_paysim_supervised_estimator(model_name, class_weight)
    model_pipeline = make_paysim_model_pipeline(estimator)
    cross_validation = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.SEED,
    )
    search = GridSearchCV(
        model_pipeline,
        param_grid=get_paysim_param_grid(model_name),
        scoring=config.CV_SCORING,
        cv=cross_validation,
        n_jobs=config.BENCHMARK_CV_N_JOBS,
        refit=True,
        return_train_score=False,
    )
    search.fit(train_features, train_target)
    best_index = int(search.best_index_)
    best_pipeline = search.best_estimator_
    cv_row = {
        "model": model_name,
        "imbalance_method": imbalance_label,
        "best_params": json.dumps(search.best_params_, sort_keys=True),
        "cv_pr_auc_mean": round(
            float(search.best_score_), config.METRIC_DECIMALS
        ),
        "cv_pr_auc_std": round(
            float(search.cv_results_["std_test_score"][best_index]),
            config.METRIC_DECIMALS,
        ),
    }

    validation_scores = evaluate.positive_class_scores(
        best_pipeline, validation_features
    )
    default_row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_B_NAME,
        model=model_name,
        imbalance_method=imbalance_label,
        threshold=config.DEFAULT_THRESHOLD,
        y_true=validation_target,
        scores=validation_scores,
    )
    tuned_threshold = evaluate.tune_threshold_max_f1(
        validation_target, validation_scores
    )
    tuned_row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_B_NAME,
        model=model_name,
        imbalance_method=imbalance_label,
        threshold=tuned_threshold,
        y_true=validation_target,
        scores=validation_scores,
    )
    info = {
        "model_name": model_name,
        "imbalance_method": imbalance_label,
        "class_weight": class_weight,
        "hyperparameters": dict(search.best_params_),
        "tuned_threshold": tuned_threshold,
        "validation_pr_auc": float(default_row["pr_auc"]),
        "validation_f1": float(tuned_row["f1"]),
    }
    return (
        [default_row, tuned_row],
        cv_row,
        validation_scores,
        tuned_threshold,
        best_pipeline,
        info,
    )


def run_isolation_forest(
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[
    list[dict[str, Any]], np.ndarray, float, Pipeline, dict[str, Any]
]:
    """Fit Isolation Forest without labels and score validation data."""
    isolation_pipeline = make_paysim_isolation_pipeline()
    # No labels are passed: the anomaly detector is fitted on features only.
    isolation_pipeline.fit(train_features)
    validation_scores = evaluate.positive_class_scores(
        isolation_pipeline, validation_features
    )
    default_row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_B_NAME,
        model="Isolation Forest",
        imbalance_method="not_applicable",
        threshold=config.DEFAULT_THRESHOLD,
        y_true=validation_target,
        scores=validation_scores,
    )
    tuned_threshold = evaluate.tune_threshold_max_f1(
        validation_target, validation_scores
    )
    tuned_row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_B_NAME,
        model="Isolation Forest",
        imbalance_method="not_applicable",
        threshold=tuned_threshold,
        y_true=validation_target,
        scores=validation_scores,
    )
    info = {
        "model_name": "Isolation Forest",
        "imbalance_method": "not_applicable",
        "class_weight": None,
        "hyperparameters": {},
        "tuned_threshold": tuned_threshold,
        "validation_pr_auc": float(default_row["pr_auc"]),
        "validation_f1": float(tuned_row["f1"]),
    }
    return (
        [default_row, tuned_row],
        validation_scores,
        tuned_threshold,
        isolation_pipeline,
        info,
    )


def plot_precision_recall_curves(
    curve_scores: dict[str, np.ndarray],
    target: pd.Series,
    title: str,
    output_path: Path,
) -> None:
    """Save precision-recall curves for several benchmark score vectors."""
    plt.switch_backend("Agg")
    figure, axis = plt.subplots(figsize=(9.5, 5.5))
    for label, scores in curve_scores.items():
        precision, recall = evaluate.precision_recall_points(target, scores)
        axis.plot(recall, precision, linewidth=1.5, label=label)
    prevalence = float(target.mean())
    axis.axhline(
        prevalence,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        label=f"Random baseline (prevalence {prevalence:.4f})",
    )
    axis.set_xlabel("Recall (fraud class)")
    axis.set_ylabel("Precision (fraud class)")
    axis.set_title(title)
    axis.set_xlim(0.0, 1.05)
    axis.set_ylim(0.0, 1.05)
    axis.grid(alpha=0.3)
    axis.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def plot_test_precision_recall(
    test_target: pd.Series,
    scores: np.ndarray,
    threshold: float,
    model_label: str,
    pr_auc: float,
    output_path: Path,
) -> None:
    """Save the held-out test precision-recall curve for the chosen model."""
    plt.switch_backend("Agg")
    precision, recall = evaluate.precision_recall_points(test_target, scores)
    metrics = evaluate.binary_metrics(test_target, scores, threshold)
    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    axis.plot(
        recall,
        precision,
        linewidth=1.8,
        label=f"{model_label}, PR-AUC = {pr_auc:.4f}",
    )
    prevalence = float(test_target.mean())
    axis.axhline(
        prevalence,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        label=f"Random baseline (prevalence {prevalence:.4f})",
    )
    axis.scatter(
        [metrics["recall"]],
        [metrics["precision"]],
        color="#d62728",
        marker="o",
        s=55,
        zorder=5,
        label=f"Frozen validation threshold ({threshold:.4f})",
    )
    axis.set_xlabel("Recall (fraud class)")
    axis.set_ylabel("Precision (fraud class)")
    axis.set_title("Held-out test precision-recall curve (Experiment B, PaySim)")
    axis.set_xlim(0.0, 1.05)
    axis.set_ylim(0.0, 1.05)
    axis.grid(alpha=0.3)
    axis.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def plot_test_confusion_matrix(
    test_target: pd.Series,
    scores: np.ndarray,
    threshold: float,
    model_label: str,
    output_path: Path,
) -> None:
    """Save the held-out test confusion matrix of the chosen model."""
    plt.switch_backend("Agg")
    metrics = evaluate.binary_metrics(test_target, scores, threshold)
    matrix = np.array(
        [
            [int(metrics["tn"]), int(metrics["fp"])],
            [int(metrics["fn"]), int(metrics["tp"])],
        ]
    )
    figure, axis = plt.subplots(figsize=(5.5, 4.6))
    axis.imshow(matrix, cmap="Blues")
    for row_position in range(2):
        for column_position in range(2):
            value = int(matrix[row_position, column_position])
            text_color = "white" if value > matrix.max() / 2 else "black"
            axis.text(
                column_position,
                row_position,
                f"{value:,}",
                ha="center",
                va="center",
                color=text_color,
            )
    axis.set_xticks([0, 1], ["Not flagged", "Flagged"])
    axis.set_yticks([0, 1], ["Legitimate", "Fraud"])
    axis.set_xlabel("Predicted decision")
    axis.set_ylabel("Actual class")
    axis.set_title(
        f"Test confusion matrix: {model_label} (threshold={threshold:.4f})",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def path_for_metadata(path: Path) -> str:
    """Return a project-relative path string when possible."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a dictionary as formatted JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def run_benchmark_analysis(
    input_path: Path,
    sample_size: int = config.PAYSIM_SAMPLE_SIZE,
    results_dir: Path = config.RESULTS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    models_dir: Path = config.MODELS_DIR,
    save_outputs: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the complete PaySim validation/freeze/test benchmark once."""
    input_path = Path(input_path)
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    models_dir = Path(models_dir)
    if save_outputs:
        results_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

    raw = load_paysim_dataset(input_path)
    dataset_summary = summarize_paysim_dataset(raw)
    full_frame = build_benchmark_frame(raw)
    del raw
    sample_frame = take_stratified_sample(full_frame, sample_size, config.SEED)
    del full_frame
    train_frame, validation_frame, test_frame = pipeline.split_model_frame(
        sample_frame, seed=config.SEED
    )
    train_features, train_target = split_paysim_features_target(train_frame)
    validation_features, validation_target = split_paysim_features_target(
        validation_frame
    )

    rows: list[dict[str, Any]] = []
    curve_scores: dict[str, np.ndarray] = {}
    tuned_thresholds: dict[str, float] = {}
    hyperparameter_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    dummy_row, _dummy_scores = fit_dummy_baseline(
        train_features, train_target, validation_features, validation_target
    )
    rows.append(dummy_row)

    threshold_rule, rule_row, rule_scores = fit_single_amount_rule(
        train_frame, validation_frame
    )
    rows.append(rule_row)
    curve_scores[
        f"Single amount rule ({config.PAYSIM_RULE_BASELINE_FEATURE})"
    ] = rule_scores
    rows.append(
        existing_rule_result_row(validation_frame, config.EXPERIMENT_B_NAME)
    )

    for model_name in config.SUPERVISED_MODELS:
        for class_weight in config.CLASS_WEIGHT_OPTIONS:
            (
                model_rows,
                cv_row,
                validation_scores,
                tuned_threshold,
                fitted_pipeline,
                info,
            ) = run_supervised_model(
                model_name,
                class_weight,
                train_features,
                train_target,
                validation_features,
                validation_target,
            )
            rows.extend(model_rows)
            hyperparameter_rows.append(cv_row)
            label = "none" if class_weight is None else str(class_weight)
            curve_label = f"{model_name} ({label})"
            curve_scores[curve_label] = validation_scores
            tuned_thresholds[curve_label] = tuned_threshold
            info["pipeline"] = fitted_pipeline
            candidates.append(info)

    (
        isolation_rows,
        isolation_scores,
        isolation_threshold,
        isolation_pipeline,
        isolation_info,
    ) = run_isolation_forest(
        train_features, validation_features, validation_target
    )
    rows.extend(isolation_rows)
    curve_scores["Isolation Forest"] = isolation_scores
    tuned_thresholds["Isolation Forest"] = isolation_threshold
    isolation_info["pipeline"] = isolation_pipeline
    candidates.append(isolation_info)

    validation_results = evaluate.results_frame(rows)
    max_validation_pr_auc = float(validation_results["pr_auc"].max())
    validation_warning = bool(
        max_validation_pr_auc > config.NEAR_PERFECT_PR_AUC_WARNING
    )
    chosen = sorted(
        candidates,
        key=lambda item: (
            -float(item["validation_pr_auc"]),
            -float(item["validation_f1"]),
            str(item["model_name"]),
            str(item["imbalance_method"]),
        ),
    )[0]

    chosen_hyperparameters = {
        key.replace("model__", ""): value
        for key, value in chosen["hyperparameters"].items()
    }
    frozen_selection = {
        "phase": "Phase 6 frozen PaySim benchmark selection (before test)",
        "experiment": config.EXPERIMENT_B_NAME,
        "seed": config.SEED,
        "sample_size_requested": int(sample_size),
        "sample_rows": int(len(sample_frame)),
        "sample_fraud_rows": int(sample_frame[TARGET_COLUMN].sum()),
        "model_name": chosen["model_name"],
        "imbalance_method": chosen["imbalance_method"],
        "class_weight": chosen["class_weight"],
        "hyperparameters": chosen_hyperparameters,
        "threshold": round(
            float(chosen["tuned_threshold"]), config.THRESHOLD_DECIMALS
        ),
        "validation_pr_auc": round(
            float(chosen["validation_pr_auc"]), config.METRIC_DECIMALS
        ),
        "validation_f1": round(
            float(chosen["validation_f1"]), config.METRIC_DECIMALS
        ),
        "selection_rule": (
            "Highest validation PR-AUC among supervised models and Isolation "
            "Forest; ties broken by higher validation-tuned F1, then model "
            "name and imbalance method. Threshold tuned on validation only."
        ),
        "model_input_columns": list(PAYSIM_FEATURE_COLUMNS),
        "excluded_columns": list(PAYSIM_EXCLUDED_COLUMNS),
        "hour_assumption": dataset_summary["hour_assumption"],
        "licence": config.PAYSIM_LICENCE,
        "source": config.PAYSIM_SOURCE,
        "citation": config.PAYSIM_CITATION,
        "frozen_before_test": True,
    }

    test_features, test_target = split_paysim_features_target(test_frame)
    test_rows: list[dict[str, Any]] = []
    dummy_test_pipeline = make_paysim_model_pipeline(
        pipeline.make_dummy_estimator()
    )
    dummy_test_pipeline.fit(train_features, train_target)
    test_rows.append(
        evaluate.make_result_row(
            experiment=config.EXPERIMENT_B_NAME,
            model="DummyClassifier (majority)",
            imbalance_method="not_applicable",
            threshold=config.DEFAULT_THRESHOLD,
            y_true=test_target,
            scores=evaluate.positive_class_scores(
                dummy_test_pipeline, test_features
            ),
        )
    )
    test_amount_scores = (
        test_frame[config.PAYSIM_RULE_BASELINE_FEATURE]
        .astype(float)
        .to_numpy()
    )
    test_rows.append(
        evaluate.make_result_row(
            experiment=config.EXPERIMENT_B_NAME,
            model=(
                "Single amount rule "
                f"({config.PAYSIM_RULE_BASELINE_FEATURE})"
            ),
            imbalance_method="not_applicable",
            threshold=threshold_rule,
            y_true=test_target,
            scores=test_amount_scores,
        )
    )
    test_rows.append(
        existing_rule_result_row(test_frame, config.EXPERIMENT_B_NAME)
    )

    chosen_test_scores: np.ndarray | None = None
    for candidate in candidates:
        test_scores = evaluate.positive_class_scores(
            candidate["pipeline"], test_features
        )
        model_name = str(candidate["model_name"])
        imbalance_label = str(candidate["imbalance_method"])
        test_rows.append(
            evaluate.make_result_row(
                experiment=config.EXPERIMENT_B_NAME,
                model=model_name,
                imbalance_method=imbalance_label,
                threshold=config.DEFAULT_THRESHOLD,
                y_true=test_target,
                scores=test_scores,
            )
        )
        test_rows.append(
            evaluate.make_result_row(
                experiment=config.EXPERIMENT_B_NAME,
                model=model_name,
                imbalance_method=imbalance_label,
                threshold=float(candidate["tuned_threshold"]),
                y_true=test_target,
                scores=test_scores,
            )
        )
        if (
            model_name == chosen["model_name"]
            and imbalance_label == chosen["imbalance_method"]
        ):
            chosen_test_scores = test_scores

    if chosen_test_scores is None:
        raise RuntimeError("Chosen benchmark candidate was not scored on test")
    test_results = evaluate.results_frame(test_rows)
    chosen_threshold = float(chosen["tuned_threshold"])
    chosen_test_metrics = evaluate.binary_metrics(
        test_target, chosen_test_scores, chosen_threshold
    )
    chosen_pr_auc_test = float(chosen_test_metrics["pr_auc"])
    max_test_pr_auc = float(test_results["pr_auc"].max())
    test_warning = bool(
        max_test_pr_auc > config.NEAR_PERFECT_PR_AUC_WARNING
    )

    validation_metadata = {
        "phase": "Phase 6 PaySim validation study (test frozen before scoring)",
        "experiment": config.EXPERIMENT_B_NAME,
        "seed": config.SEED,
        "input": path_for_metadata(input_path),
        "dataset_rows": dataset_summary["rows"],
        "dataset_fraud_rows": dataset_summary["fraud_rows"],
        "sample": {
            "requested": int(sample_size),
            "rows": int(len(sample_frame)),
            "fraud_rows": int(sample_frame[TARGET_COLUMN].sum()),
            "fraud_rate": round(
                float(sample_frame[TARGET_COLUMN].mean()), 6
            ),
            "sampled_after_full_file_history": True,
        },
        "split": {
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(validation_frame)),
            "test_rows": int(len(test_frame)),
            "train_fraud": int(train_frame[TARGET_COLUMN].sum()),
            "validation_fraud": int(validation_frame[TARGET_COLUMN].sum()),
            "test_fraud": int(test_frame[TARGET_COLUMN].sum()),
        },
        "cv_folds": config.CV_FOLDS,
        "cv_scoring": config.CV_SCORING,
        "rule_baseline": {
            "feature": config.PAYSIM_RULE_BASELINE_FEATURE,
            "threshold_chosen_on_training": round(
                threshold_rule, config.THRESHOLD_DECIMALS
            ),
        },
        "tuned_thresholds_on_validation": {
            key: round(float(value), config.THRESHOLD_DECIMALS)
            for key, value in tuned_thresholds.items()
        },
        "model_input_columns": list(PAYSIM_FEATURE_COLUMNS),
        "excluded_columns": list(PAYSIM_EXCLUDED_COLUMNS),
        "hour_assumption": dataset_summary["hour_assumption"],
        "validation_rows": int(len(validation_results)),
        "max_validation_pr_auc": round(
            max_validation_pr_auc, config.METRIC_DECIMALS
        ),
        "near_perfect_warning": validation_warning,
        "warning_threshold": config.NEAR_PERFECT_PR_AUC_WARNING,
        "sender_history_used": False,
        "business_rules_applied": False,
        "business_rules_note": (
            "Business rules and cost assumptions belong to Experiment A; they "
            "are not applied to PaySim."
        ),
    }
    test_metadata = {
        "phase": "Phase 6 PaySim held-out test evaluation (frozen selection)",
        "experiment": config.EXPERIMENT_B_NAME,
        "seed": config.SEED,
        "input": path_for_metadata(input_path),
        "split": {
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(validation_frame)),
            "test_rows": int(len(test_frame)),
            "test_fraud_rows": int(test_target.sum()),
        },
        "frozen_selection": {
            "model_name": frozen_selection["model_name"],
            "imbalance_method": frozen_selection["imbalance_method"],
            "hyperparameters": frozen_selection["hyperparameters"],
            "threshold": frozen_selection["threshold"],
            "frozen_before_test": True,
            "selection_file": path_for_metadata(
                models_dir / Path(config.BENCHMARK_THRESHOLDS_PATH).name
            ),
        },
        "test_rows": int(len(test_results)),
        "chosen_model_test_pr_auc": round(
            chosen_pr_auc_test, config.METRIC_DECIMALS
        ),
        "chosen_model_test_metrics_at_frozen_threshold": {
            key: (
                round(float(value), config.METRIC_DECIMALS)
                if key in {"precision", "recall", "f1"}
                else (
                    round(float(value), config.METRIC_DECIMALS)
                    if key == "pr_auc"
                    else int(value)
                )
            )
            for key, value in chosen_test_metrics.items()
        },
        "max_test_pr_auc": round(max_test_pr_auc, config.METRIC_DECIMALS),
        "near_perfect_warning": test_warning,
        "warning_threshold": config.NEAR_PERFECT_PR_AUC_WARNING,
        "model_input_columns": list(PAYSIM_FEATURE_COLUMNS),
        "excluded_columns": list(PAYSIM_EXCLUDED_COLUMNS),
        "hour_assumption": dataset_summary["hour_assumption"],
        "business_rules_applied": False,
    }

    if save_outputs:
        validation_results.to_csv(
            results_dir / "benchmark_validation_results.csv", index=False
        )
        test_results.to_csv(
            results_dir / "benchmark_test_results.csv", index=False
        )
        pd.DataFrame(hyperparameter_rows).to_csv(
            results_dir / "benchmark_validation_hyperparameters.csv",
            index=False,
        )
        _write_json(
            results_dir / "benchmark_dataset_summary.json",
            dataset_summary,
        )
        _write_json(
            results_dir / "benchmark_validation_metadata.json",
            validation_metadata,
        )
        _write_json(
            results_dir / "benchmark_test_metadata.json",
            test_metadata,
        )
        _write_json(
            models_dir / Path(config.BENCHMARK_THRESHOLDS_PATH).name,
            frozen_selection,
        )
        plot_precision_recall_curves(
            curve_scores,
            validation_target,
            "Validation precision-recall curves (Experiment B, PaySim)",
            figures_dir
            / "benchmark_validation_precision_recall_curves.png",
        )
        plot_test_precision_recall(
            test_target,
            chosen_test_scores,
            chosen_threshold,
            (
                f"{frozen_selection['model_name']} "
                f"({frozen_selection['imbalance_method']})"
            ),
            chosen_pr_auc_test,
            figures_dir / "benchmark_test_precision_recall_curve.png",
        )
        plot_test_confusion_matrix(
            test_target,
            chosen_test_scores,
            chosen_threshold,
            (
                f"{frozen_selection['model_name']} "
                f"({frozen_selection['imbalance_method']})"
            ),
            figures_dir / "benchmark_test_confusion_matrix.png",
        )

    if verbose:
        print(
            f"Loaded PaySim {path_for_metadata(input_path)}: "
            f"{dataset_summary['rows']:,} rows, "
            f"{dataset_summary['fraud_rows']:,} fraud "
            f"({dataset_summary['fraud_rate']:.6f}), "
            f"{dataset_summary['is_flagged_fraud_rows']} isFlaggedFraud rows "
            f"(expected {dataset_summary['expected_rows']:,} rows / "
            f"{dataset_summary['expected_fraud_rows']:,} fraud)"
        )
        print(
            "nameOrig repetition: "
            f"{dataset_summary['repeated_senders']:,} repeated senders, "
            f"{dataset_summary['rows_with_repeated_sender']:,} rows "
            f"({dataset_summary['rows_with_repeated_sender_share']:.6f}); "
            "sender history not used"
        )
        print(
            f"Stratified sample (seed {config.SEED}): "
            f"rows={len(sample_frame):,}, "
            f"fraud={int(sample_frame[TARGET_COLUMN].sum()):,}; split "
            f"train={len(train_frame):,}, validation={len(validation_frame):,}, "
            f"test={len(test_frame):,}"
        )
        display_columns = [
            "model",
            "imbalance_method",
            "threshold",
            "precision",
            "recall",
            "f1",
            "pr_auc",
        ]
        print("PaySim validation results:")
        print(validation_results[display_columns].to_string(index=False))
        print(
            "Frozen benchmark selection: "
            f"{frozen_selection['model_name']} "
            f"({frozen_selection['imbalance_method']}), "
            f"threshold={frozen_selection['threshold']:.6f}, "
            f"validation PR-AUC={frozen_selection['validation_pr_auc']:.4f}"
        )
        print("PaySim held-out test results:")
        print(test_results[display_columns].to_string(index=False))
        if save_outputs:
            print(
                "Wrote "
                f"{results_dir / 'benchmark_dataset_summary.json'}, "
                f"{results_dir / 'benchmark_validation_results.csv'}, "
                f"{results_dir / 'benchmark_validation_hyperparameters.csv'}, "
                f"{results_dir / 'benchmark_validation_metadata.json'}, "
                f"{results_dir / 'benchmark_test_results.csv'}, "
                f"{results_dir / 'benchmark_test_metadata.json'}, "
                f"{models_dir / Path(config.BENCHMARK_THRESHOLDS_PATH).name}, "
                f"{figures_dir / 'benchmark_validation_precision_recall_curves.png'}, "
                f"{figures_dir / 'benchmark_test_precision_recall_curve.png'}, "
                f"{figures_dir / 'benchmark_test_confusion_matrix.png'}"
            )
        if validation_warning or test_warning:
            print(
                "WARNING: PR-AUC above "
                f"{config.NEAR_PERFECT_PR_AUC_WARNING}. Investigate leakage "
                "or too-easy data using validation results."
            )

    return {
        "dataset_summary": dataset_summary,
        "validation_results": validation_results,
        "test_results": test_results,
        "frozen_selection": frozen_selection,
        "validation_metadata": validation_metadata,
        "test_metadata": test_metadata,
    }


def write_paysim_sample(
    input_path: Path = config.PAYSIM_DEFAULT_INPUT,
    output_path: Path = config.PAYSIM_SAMPLE_PATH,
    sample_size: int = config.PAYSIM_SAMPLE_ROWS,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Write a small seeded stratified PaySim sample with all raw columns."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    validate_paysim_columns(read_paysim_header(input_path))
    frame = pd.read_csv(input_path, dtype=PAYSIM_DTYPES)
    if sample_size > len(frame):
        raise ValueError("sample_size cannot exceed the number of PaySim rows")
    selected, _unused = train_test_split(
        np.arange(len(frame), dtype=np.int64),
        train_size=int(sample_size),
        stratify=frame["isFraud"].to_numpy(dtype=int),
        random_state=seed,
    )
    sample = frame.iloc[np.sort(selected)].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False)
    return sample


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for the PaySim benchmark."""
    args = parse_args(argv)
    run_benchmark_analysis(
        input_path=args.input,
        sample_size=args.sample_size,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        models_dir=args.models_dir,
        save_outputs=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
