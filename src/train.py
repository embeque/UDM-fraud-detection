"""Train and compare Experiment A fraud models on validation data.

This phase runs the validation study only. The test split is created and kept
untouched until the business rules and decision thresholds are frozen in the
next phase. Every model is fitted on the training split; hyperparameters are
chosen with StratifiedKFold on the training split; thresholds are chosen on
validation. No test labels or scores are used here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src import config, decision, evaluate, pipeline, rules
from src.features import ENGINEERED_FEATURES, build_features
from src.generator import RAW_COLUMNS

RAW_SCREEN_NUMERIC_COLUMNS = [
    "amount",
    "balance_before",
    "failed_pin_attempts",
    "account_age_days",
    "is_new_device",
    "is_new_receiver",
]
RAW_SCREEN_CATEGORICAL_COLUMNS = ["txn_type", "channel", "kyc_level", "city"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the validation training study."""
    parser = argparse.ArgumentParser(
        description="Train Experiment A models and evaluate on validation data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=config.DATA_GENERATED_DIR / "transactions.csv",
        help="Path to the generated transactions CSV.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help="Directory for result tables and metadata.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=config.FIGURES_DIR,
        help="Directory for validation plots.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=config.MODELS_DIR,
        help="Directory with frozen model and thresholds (with --final).",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help=(
            "Evaluate frozen model and thresholds on the held-out test split "
            "instead of running the validation study."
        ),
    )
    return parser.parse_args(argv)


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Read the generated transactions CSV and validate its raw columns."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run `python -m src.generator` first."
        )
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Input CSV is missing columns: " + ", ".join(missing))
    for column in ("is_new_device", "is_new_receiver", "is_fraud"):
        frame[column] = frame[column].astype(bool)
    return frame


def feature_auc_screen(raw_df: pd.DataFrame, train_index: pd.Index) -> pd.DataFrame:
    """Screen every raw and engineered feature on the training split only.

    A single feature with ROC-AUC above 0.95 would suggest leakage or data that
    is too easy, so the function asserts that this never happens.
    """
    engineered = build_features(raw_df)
    train_raw = raw_df.loc[train_index]
    target = train_raw["is_fraud"].astype(int)

    records: list[dict[str, Any]] = []
    for column in RAW_SCREEN_NUMERIC_COLUMNS:
        auc = roc_auc_score(target, train_raw[column].astype(float))
        records.append({"feature": column, "feature_group": "raw", "auc": float(auc)})
    hour_auc = roc_auc_score(target, train_raw["timestamp"].dt.hour)
    records.append({"feature": "hour", "feature_group": "raw", "auc": float(hour_auc)})

    for column in RAW_SCREEN_CATEGORICAL_COLUMNS:
        observed = sorted(train_raw[column].dropna().astype(str).unique())
        for value in observed:
            indicator = (train_raw[column].astype(str) == value).astype(int)
            auc = roc_auc_score(target, indicator)
            records.append(
                {
                    "feature": f"{column}={value}",
                    "feature_group": "raw",
                    "auc": float(auc),
                }
            )

    train_engineered = engineered.loc[train_index]
    for column in ENGINEERED_FEATURES:
        values = train_engineered[column].astype(float)
        filled = values.fillna(values.median())
        auc = roc_auc_score(target, filled)
        records.append(
            {"feature": column, "feature_group": "engineered", "auc": float(auc)}
        )

    table = pd.DataFrame(records).sort_values("auc", ascending=False).reset_index(
        drop=True
    )
    table = table[["feature", "feature_group", "auc"]]
    maximum = float(table["auc"].max())
    if maximum > config.MAX_SINGLE_FEATURE_AUC:
        worst = table.iloc[0]
        raise AssertionError(
            f"Single feature {worst['feature']} has training ROC-AUC "
            f"{maximum:.4f}, above {config.MAX_SINGLE_FEATURE_AUC}"
        )
    return table


def fit_single_ratio_rule(
    train_frame: pd.DataFrame, validation_frame: pd.DataFrame
) -> tuple[float, dict[str, Any], np.ndarray, float]:
    """Fit the single ratio rule baseline with its threshold chosen on training."""
    feature = config.RULE_BASELINE_FEATURE
    train_y = train_frame["is_fraud"].astype(int)
    validation_y = validation_frame["is_fraud"].astype(int)
    train_values = train_frame[feature].astype(float)
    validation_values = validation_frame[feature].astype(float)
    train_median = float(train_values.median())
    train_scores = train_values.fillna(train_median).to_numpy()
    validation_scores = validation_values.fillna(train_median).to_numpy()

    threshold = evaluate.tune_threshold_max_f1(train_y, train_scores)
    row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_A_NAME,
        model=f"Single ratio rule ({feature})",
        imbalance_method="not_applicable",
        threshold=threshold,
        y_true=validation_y,
        scores=validation_scores,
    )
    return threshold, row, validation_scores, train_median


def fit_dummy_baseline(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit and score the majority-class DummyClassifier baseline."""
    dummy_pipeline = pipeline.make_model_pipeline(pipeline.make_dummy_estimator())
    dummy_pipeline.fit(train_features, train_target)
    validation_scores = evaluate.positive_class_scores(
        dummy_pipeline, validation_features
    )
    row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_A_NAME,
        model="DummyClassifier (majority)",
        imbalance_method="not_applicable",
        threshold=config.DEFAULT_THRESHOLD,
        y_true=validation_target,
        scores=validation_scores,
    )
    return row, validation_scores


def run_supervised_model(
    model_name: str,
    class_weight: str | None,
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray, float]:
    """Tune one supervised model on training data and score validation data."""
    imbalance_label = "none" if class_weight is None else str(class_weight)
    estimator = pipeline.make_supervised_estimator(model_name, class_weight)
    model_pipeline = pipeline.make_model_pipeline(estimator)
    cross_validation = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.SEED,
    )
    search = GridSearchCV(
        model_pipeline,
        param_grid=pipeline.get_param_grid(model_name),
        scoring=config.CV_SCORING,
        cv=cross_validation,
        n_jobs=config.N_JOBS,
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
        "cv_pr_auc_mean": round(float(search.best_score_), config.METRIC_DECIMALS),
        "cv_pr_auc_std": round(
            float(search.cv_results_["std_test_score"][best_index]),
            config.METRIC_DECIMALS,
        ),
    }

    validation_scores = evaluate.positive_class_scores(
        best_pipeline, validation_features
    )
    default_row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_A_NAME,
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
        experiment=config.EXPERIMENT_A_NAME,
        model=model_name,
        imbalance_method=imbalance_label,
        threshold=tuned_threshold,
        y_true=validation_target,
        scores=validation_scores,
    )
    return [default_row, tuned_row], cv_row, validation_scores, tuned_threshold


def run_isolation_forest(
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[list[dict[str, Any]], np.ndarray, float]:
    """Fit Isolation Forest without labels and score validation data."""
    isolation_pipeline = pipeline.make_isolation_forest_pipeline()
    # No labels are passed: the anomaly detector is fitted on features only.
    isolation_pipeline.fit(train_features)
    validation_scores = evaluate.positive_class_scores(
        isolation_pipeline, validation_features
    )
    default_row = evaluate.make_result_row(
        experiment=config.EXPERIMENT_A_NAME,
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
        experiment=config.EXPERIMENT_A_NAME,
        model="Isolation Forest",
        imbalance_method="not_applicable",
        threshold=tuned_threshold,
        y_true=validation_target,
        scores=validation_scores,
    )
    return [default_row, tuned_row], validation_scores, tuned_threshold


def plot_validation_pr_curves(
    curve_scores: dict[str, np.ndarray],
    validation_target: pd.Series,
    output_path: Path,
) -> None:
    """Save precision-recall curves for the validation study."""
    plt.switch_backend("Agg")
    figure, axis = plt.subplots(figsize=(9.5, 5.5))
    for label, scores in curve_scores.items():
        precision, recall = evaluate.precision_recall_points(
            validation_target, scores
        )
        axis.plot(recall, precision, linewidth=1.5, label=label)
    prevalence = float(validation_target.mean())
    axis.axhline(
        prevalence,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        label=f"Random baseline (prevalence {prevalence:.3f})",
    )
    axis.set_xlabel("Recall (fraud class)")
    axis.set_ylabel("Precision (fraud class)")
    axis.set_title("Validation precision-recall curves (Experiment A)")
    axis.set_xlim(0.0, 1.05)
    axis.set_ylim(0.0, 1.05)
    axis.grid(alpha=0.3)
    axis.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def path_for_metadata(path: Path) -> str:
    """Return a project-relative path string when possible."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def run_validation_study(
    input_path: Path, results_dir: Path, figures_dir: Path
) -> pd.DataFrame:
    """Run the full validation model comparison and save all outputs."""
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_dataset(Path(input_path))
    model_frame = pipeline.build_model_frame(raw)
    train_frame, validation_frame, test_frame = pipeline.split_model_frame(
        model_frame, seed=config.SEED
    )
    train_features, train_target = pipeline.split_features_target(train_frame)
    validation_features, validation_target = pipeline.split_features_target(
        validation_frame
    )

    # Required leakage screen: no single feature above 0.95 on training data.
    feature_screen = feature_auc_screen(raw, train_frame.index)
    feature_screen.round(4).to_csv(
        results_dir / "training_feature_auc_screen.csv", index=False
    )
    top_feature = feature_screen.iloc[0]

    rows: list[dict[str, Any]] = []
    curve_scores: dict[str, np.ndarray] = {}
    tuned_thresholds: dict[str, float] = {}

    dummy_row, _ = fit_dummy_baseline(
        train_features, train_target, validation_features, validation_target
    )
    rows.append(dummy_row)

    rule_threshold, rule_row, rule_scores, rule_median = fit_single_ratio_rule(
        train_frame, validation_frame
    )
    rows.append(rule_row)
    curve_scores["Single ratio rule (amount_to_balance)"] = rule_scores

    hyperparameter_rows: list[dict[str, Any]] = []
    for model_name in config.SUPERVISED_MODELS:
        for class_weight in config.CLASS_WEIGHT_OPTIONS:
            model_rows, cv_row, validation_scores, tuned_threshold = (
                run_supervised_model(
                    model_name,
                    class_weight,
                    train_features,
                    train_target,
                    validation_features,
                    validation_target,
                )
            )
            rows.extend(model_rows)
            hyperparameter_rows.append(cv_row)
            imbalance_label = "none" if class_weight is None else str(class_weight)
            curve_label = f"{model_name} ({imbalance_label})"
            curve_scores[curve_label] = validation_scores
            tuned_thresholds[curve_label] = tuned_threshold

    isolation_rows, isolation_scores, isolation_threshold = run_isolation_forest(
        train_features, validation_features, validation_target
    )
    rows.extend(isolation_rows)
    curve_scores["Isolation Forest"] = isolation_scores
    tuned_thresholds["Isolation Forest"] = isolation_threshold

    results = evaluate.results_frame(rows)
    results.to_csv(results_dir / "validation_results.csv", index=False)
    pd.DataFrame(hyperparameter_rows).to_csv(
        results_dir / "validation_hyperparameters.csv", index=False
    )
    plot_validation_pr_curves(
        curve_scores,
        validation_target,
        figures_dir / "validation_precision_recall_curves.png",
    )

    max_pr_auc = float(results["pr_auc"].max())
    metadata = {
        "phase": "Phase 3 validation study (test split not scored)",
        "experiment": config.EXPERIMENT_A_NAME,
        "seed": config.SEED,
        "input": path_for_metadata(Path(input_path)),
        "split": {
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(validation_frame)),
            "test_rows": int(len(test_frame)),
            "train_fraud": int(train_frame["is_fraud"].sum()),
            "validation_fraud": int(validation_frame["is_fraud"].sum()),
            "test_fraud": int(test_frame["is_fraud"].sum()),
        },
        "cv_folds": config.CV_FOLDS,
        "cv_scoring": config.CV_SCORING,
        "max_single_feature_auc": {
            "value": round(float(top_feature["auc"]), 4),
            "feature": str(top_feature["feature"]),
            "threshold": config.MAX_SINGLE_FEATURE_AUC,
        },
        "rule_baseline": {
            "feature": config.RULE_BASELINE_FEATURE,
            "threshold_chosen_on_training": round(rule_threshold, 6),
            "training_median_fill": round(rule_median, 4),
        },
        "tuned_thresholds_on_validation": {
            key: round(float(value), 6)
            for key, value in tuned_thresholds.items()
        },
        "max_validation_pr_auc": round(max_pr_auc, 4),
        "near_perfect_warning": bool(
            max_pr_auc > config.NEAR_PERFECT_PR_AUC_WARNING
        ),
    }
    with open(results_dir / "validation_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Loaded {len(raw):,} raw rows from {path_for_metadata(Path(input_path))}")
    print(
        "Split (stratified, seed 42): "
        f"train={len(train_frame):,}, validation={len(validation_frame):,}, "
        f"test={len(test_frame):,} (test held out)"
    )
    print(
        f"Training single-feature AUC screen: max {top_feature['auc']:.4f} "
        f"({top_feature['feature']}), below {config.MAX_SINGLE_FEATURE_AUC}"
    )
    print(f"Single ratio rule threshold chosen on training: {rule_threshold:.6f}")
    print("Validation results (thresholds and scores chosen on validation only):")
    display_columns = [
        "model",
        "imbalance_method",
        "threshold",
        "precision",
        "recall",
        "f1",
        "pr_auc",
    ]
    print(results[display_columns].to_string(index=False))
    print(f"Wrote {results_dir / 'validation_results.csv'} ({len(results)} rows)")
    print(
        "Wrote "
        f"{results_dir / 'validation_hyperparameters.csv'}, "
        f"{results_dir / 'training_feature_auc_screen.csv'}, "
        f"{results_dir / 'validation_metadata.json'}, "
        f"{figures_dir / 'validation_precision_recall_curves.png'}"
    )
    if metadata["near_perfect_warning"]:
        print(
            "WARNING: validation PR-AUC above 0.98. Investigate leakage or "
            "easy data before continuing."
        )
    return results


def plot_test_precision_recall(
    test_target: pd.Series,
    chosen_scores: np.ndarray,
    combined_predictions: np.ndarray,
    rules_predictions: np.ndarray,
    chosen_pr_auc: float,
    output_path: Path,
) -> None:
    """Save the held-out test precision-recall curve with operating points."""
    plt.switch_backend("Agg")
    precision, recall = evaluate.precision_recall_points(test_target, chosen_scores)
    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    axis.plot(
        recall,
        precision,
        linewidth=1.8,
        label=f"Random Forest (none), PR-AUC = {chosen_pr_auc:.4f}",
    )
    prevalence = float(test_target.mean())
    axis.axhline(
        prevalence,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        label=f"Random baseline (prevalence {prevalence:.3f})",
    )
    combined_metrics = evaluate.binary_metrics_from_predictions(
        test_target, combined_predictions
    )
    rules_metrics = evaluate.binary_metrics_from_predictions(
        test_target, rules_predictions
    )
    axis.scatter(
        [combined_metrics["recall"]],
        [combined_metrics["precision"]],
        color="#d62728",
        marker="o",
        s=55,
        zorder=5,
        label="Model + rules (frozen thresholds)",
    )
    axis.scatter(
        [rules_metrics["recall"]],
        [rules_metrics["precision"]],
        color="#9467bd",
        marker="s",
        s=55,
        zorder=5,
        label="Rules only",
    )
    axis.set_xlabel("Recall (fraud class)")
    axis.set_ylabel("Precision (fraud class)")
    axis.set_title("Held-out test precision-recall curve (Experiment A)")
    axis.set_xlim(0.0, 1.05)
    axis.set_ylim(0.0, 1.05)
    axis.grid(alpha=0.3)
    axis.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def plot_test_confusion_matrices(
    test_target: pd.Series,
    model_only_predictions: np.ndarray,
    combined_predictions: np.ndarray,
    t_review: float,
    t_block: float,
    output_path: Path,
) -> None:
    """Save test confusion matrices for model-only and model+rules decisions."""
    plt.switch_backend("Agg")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    panels = [
        ("Model only (Review/Block flagged)", model_only_predictions),
        ("Model + rules (Review/Block flagged)", combined_predictions),
    ]
    for axis, (title, predictions) in zip(axes, panels):
        metrics = evaluate.binary_metrics_from_predictions(
            test_target, predictions
        )
        matrix = np.array(
            [
                [int(metrics["tn"]), int(metrics["fp"])],
                [int(metrics["fn"]), int(metrics["tp"])],
            ]
        )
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
        axis.set_title(title, fontsize=10)
    figure.suptitle(
        f"Held-out test confusion matrices (t_review={t_review:.2f}, "
        f"t_block={t_block:.2f})"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def run_final_evaluation(
    input_path: Path,
    results_dir: Path,
    figures_dir: Path,
    models_dir: Path = config.MODELS_DIR,
) -> pd.DataFrame:
    """Score the held-out test split with frozen model and thresholds only."""
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    models_dir = Path(models_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / Path(config.FINAL_MODEL_PATH).name
    thresholds_path = models_dir / Path(config.DECISION_THRESHOLDS_PATH).name
    for required_path in (model_path, thresholds_path):
        if not required_path.exists():
            raise FileNotFoundError(
                f"Frozen decision artifact not found: {required_path}. "
                "Run `python -m src.decision` first."
            )
    hyperparameters_path = results_dir / "validation_hyperparameters.csv"
    metadata_path = results_dir / "validation_metadata.json"
    for required_path in (hyperparameters_path, metadata_path):
        if not required_path.exists():
            raise FileNotFoundError(
                f"Validation output not found: {required_path}. "
                "Run `python -m src.train` first."
            )

    with open(thresholds_path, encoding="utf-8") as handle:
        frozen = json.load(handle)
    with open(metadata_path, encoding="utf-8") as handle:
        validation_metadata = json.load(handle)
    t_review = float(frozen["t_review"])
    t_block = float(frozen["t_block"])
    if t_block <= t_review:
        raise ValueError("Frozen thresholds must satisfy t_block > t_review")
    hyperparameters_frame = pd.read_csv(hyperparameters_path)

    raw = load_raw_dataset(Path(input_path))
    model_frame = pipeline.build_model_frame(raw)
    train_frame, _validation_frame, test_frame = pipeline.split_model_frame(
        model_frame, seed=config.SEED
    )
    train_features, train_target = pipeline.split_features_target(train_frame)
    test_features, test_target = pipeline.split_features_target(test_frame)
    test_y = test_target.to_numpy(dtype=int)
    test_amounts = test_frame["amount"].to_numpy(dtype=float)

    frozen_pipeline = joblib.load(model_path)
    chosen_scores = evaluate.positive_class_scores(frozen_pipeline, test_features)
    chosen_pr_auc = float(
        evaluate.binary_metrics(
            test_y, chosen_scores, threshold=config.DEFAULT_THRESHOLD
        )["pr_auc"]
    )

    rows: list[dict[str, Any]] = []
    dummy_pipeline = pipeline.make_model_pipeline(pipeline.make_dummy_estimator())
    dummy_pipeline.fit(train_features, train_target)
    dummy_scores = evaluate.positive_class_scores(dummy_pipeline, test_features)
    rows.append(
        evaluate.make_result_row(
            experiment=config.EXPERIMENT_A_NAME,
            model="DummyClassifier (majority)",
            imbalance_method="not_applicable",
            threshold=config.DEFAULT_THRESHOLD,
            y_true=test_target,
            scores=dummy_scores,
        )
    )

    rule_feature = config.RULE_BASELINE_FEATURE
    training_median = float(train_frame[rule_feature].astype(float).median())
    ratio_scores = (
        test_frame[rule_feature].astype(float).fillna(training_median).to_numpy()
    )
    ratio_threshold = float(
        validation_metadata["rule_baseline"]["threshold_chosen_on_training"]
    )
    rows.append(
        evaluate.make_result_row(
            experiment=config.EXPERIMENT_A_NAME,
            model=f"Single ratio rule ({rule_feature})",
            imbalance_method="not_applicable",
            threshold=ratio_threshold,
            y_true=test_target,
            scores=ratio_scores,
        )
    )

    frozen_model_name = str(frozen["model_name"])
    frozen_imbalance = str(frozen["imbalance_method"])
    for _, parameter_row in hyperparameters_frame.iterrows():
        model_name = str(parameter_row["model"])
        imbalance_label = str(parameter_row["imbalance_method"])
        class_weight = None if imbalance_label == "none" else imbalance_label
        if model_name == frozen_model_name and imbalance_label == frozen_imbalance:
            # Use the frozen artifact for the chosen model configuration.
            model_scores = chosen_scores
        else:
            parameters = decision.clean_hyperparameters(
                json.loads(str(parameter_row["best_params"]))
            )
            estimator = pipeline.make_supervised_estimator(
                model_name, class_weight
            )
            estimator.set_params(**parameters)
            fitted_pipeline = pipeline.make_model_pipeline(estimator)
            fitted_pipeline.fit(train_features, train_target)
            model_scores = evaluate.positive_class_scores(
                fitted_pipeline, test_features
            )
        rows.append(
            evaluate.make_result_row(
                experiment=config.EXPERIMENT_A_NAME,
                model=model_name,
                imbalance_method=imbalance_label,
                threshold=config.DEFAULT_THRESHOLD,
                y_true=test_target,
                scores=model_scores,
            )
        )
        threshold_key = f"{model_name} ({imbalance_label})"
        tuned_threshold = float(
            validation_metadata["tuned_thresholds_on_validation"][threshold_key]
        )
        rows.append(
            evaluate.make_result_row(
                experiment=config.EXPERIMENT_A_NAME,
                model=model_name,
                imbalance_method=imbalance_label,
                threshold=tuned_threshold,
                y_true=test_target,
                scores=model_scores,
            )
        )

    isolation_pipeline = pipeline.make_isolation_forest_pipeline()
    isolation_pipeline.fit(train_features)
    isolation_scores = evaluate.positive_class_scores(
        isolation_pipeline, test_features
    )
    rows.append(
        evaluate.make_result_row(
            experiment=config.EXPERIMENT_A_NAME,
            model="Isolation Forest",
            imbalance_method="not_applicable",
            threshold=config.DEFAULT_THRESHOLD,
            y_true=test_target,
            scores=isolation_scores,
        )
    )
    isolation_threshold = float(
        validation_metadata["tuned_thresholds_on_validation"]["Isolation Forest"]
    )
    rows.append(
        evaluate.make_result_row(
            experiment=config.EXPERIMENT_A_NAME,
            model="Isolation Forest",
            imbalance_method="not_applicable",
            threshold=isolation_threshold,
            y_true=test_target,
            scores=isolation_scores,
        )
    )

    test_hits, test_rule_codes = decision.evaluate_rules_frame(test_features)
    test_rule_counts = decision.count_rule_hits(test_hits)
    pd.DataFrame(
        [
            {
                "rule_id": rule_id,
                "action": rules.RULE_DEFINITIONS[rule_id].action,
                "test_hits": hit_count,
            }
            for rule_id, hit_count in test_rule_counts.items()
        ]
    ).to_csv(results_dir / "test_rule_hit_counts.csv", index=False)
    rules_predictions = (test_rule_codes > 0).astype(int)
    rows.append(
        evaluate.make_hard_result_row(
            experiment=config.EXPERIMENT_A_NAME,
            model="Rules only",
            imbalance_method="not_applicable",
            threshold="n/a",
            y_true=test_target,
            predictions=rules_predictions,
            pr_auc=float("nan"),
        )
    )

    model_only_codes = decision.model_decision_codes(
        chosen_scores, t_review, t_block
    )
    combined_codes = decision.combine_decision_codes(
        model_only_codes, test_rule_codes
    )
    model_only_predictions = (model_only_codes > 0).astype(int)
    combined_predictions = (combined_codes > 0).astype(int)
    combined_threshold_text = (
        f"review={t_review:.4f}; block={t_block:.4f}"
    )
    rows.append(
        evaluate.make_hard_result_row(
            experiment=config.EXPERIMENT_A_NAME,
            model=f"Model + rules ({frozen_model_name}, {frozen_imbalance})",
            imbalance_method=frozen_imbalance,
            threshold=combined_threshold_text,
            y_true=test_target,
            predictions=combined_predictions,
            pr_auc=chosen_pr_auc,
        )
    )

    results = evaluate.results_frame(rows)
    results.to_csv(results_dir / "test_results.csv", index=False)

    test_comparison = decision.build_system_comparison(
        test_y,
        test_amounts,
        chosen_scores,
        test_rule_codes,
        frozen["model_only_validation_thresholds"],
        {"t_review": t_review, "t_block": t_block},
    )
    test_comparison.to_csv(
        results_dir / "test_decision_comparison.csv", index=False
    )
    plot_test_precision_recall(
        test_target,
        chosen_scores,
        combined_predictions,
        rules_predictions,
        chosen_pr_auc,
        figures_dir / "test_precision_recall_curve.png",
    )
    plot_test_confusion_matrices(
        test_target,
        model_only_predictions,
        combined_predictions,
        t_review,
        t_block,
        figures_dir / "test_confusion_matrices.png",
    )
    test_metadata = {
        "phase": "Phase 4 final held-out test evaluation (frozen model + thresholds)",
        "experiment": config.EXPERIMENT_A_NAME,
        "seed": config.SEED,
        "input": path_for_metadata(Path(input_path)),
        "frozen_artifacts": {
            "model": path_for_metadata(model_path),
            "thresholds": path_for_metadata(thresholds_path),
        },
        "frozen_decision": {
            "model_name": frozen_model_name,
            "imbalance_method": frozen_imbalance,
            "t_review": t_review,
            "t_block": t_block,
        },
        "split": {
            "train_rows": int(len(train_frame)),
            "test_rows": int(len(test_frame)),
            "test_fraud_rows": int(test_y.sum()),
        },
        "test_results_rows": int(len(results)),
        "test_rule_rows_with_any_hit": int(
            sum(1 for hits in test_hits if hits)
        ),
        "test_rule_hit_counts": test_rule_counts,
        "chosen_model_test_pr_auc": round(chosen_pr_auc, config.METRIC_DECIMALS),
        "near_perfect_pr_auc_warning": bool(
            chosen_pr_auc > config.NEAR_PERFECT_PR_AUC_WARNING
        ),
        "pr_auc_note": (
            "Rules only has no ranking score, so PR-AUC is blank. For Model + "
            "rules, PR-AUC is the chosen model's threshold-free ranking score; "
            "precision, recall, F1 and counts use Review/Block as positive."
        ),
        "combined_test_cost_pkr": float(
            test_comparison.loc[
                test_comparison["system"] == "Model + rules", "total_cost_pkr"
            ].iloc[0]
        ),
    }
    with open(results_dir / "test_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(test_metadata, handle, indent=2)

    print(
        f"Loaded frozen model {path_for_metadata(model_path)} and thresholds "
        f"t_review={t_review:.2f}, t_block={t_block:.2f}"
    )
    print(
        "Test split (untouched until now): "
        f"rows={len(test_frame):,}, fraud={int(test_y.sum())}"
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
    print("Held-out test results:")
    print(results[display_columns].to_string(index=False))
    print("Test decision system comparison at frozen thresholds:")
    print(test_comparison.to_string(index=False))
    print(
        "Wrote "
        f"{results_dir / 'test_results.csv'}, "
        f"{results_dir / 'test_decision_comparison.csv'}, "
        f"{results_dir / 'test_metadata.json'}, "
        f"{results_dir / 'test_rule_hit_counts.csv'}, "
        f"{figures_dir / 'test_precision_recall_curve.png'}, "
        f"{figures_dir / 'test_confusion_matrices.png'}"
    )
    if test_metadata["near_perfect_pr_auc_warning"]:
        print(
            "WARNING: test PR-AUC above 0.98. Investigate leakage or easy data."
        )
    return results


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for validation or final test evaluation."""
    args = parse_args(argv)
    if args.final:
        run_final_evaluation(
            args.input, args.results_dir, args.figures_dir, args.models_dir
        )
    else:
        run_validation_study(args.input, args.results_dir, args.figures_dir)


if __name__ == "__main__":
    main()
