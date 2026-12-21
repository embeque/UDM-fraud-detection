"""Decision logic, cost analysis and threshold freezing for Experiment A.

Model scores and business rules are combined into Approve / Review / Block.
Rules can only escalate a decision. Thresholds are searched on validation data
only by minimising total cost, then the chosen model and thresholds are frozen
to disk before the test split is ever scored.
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

from src import config, evaluate, pipeline, rules
from src.features import TIME_FEATURES, compute_time_features
from src.rules import RuleHit

THRESHOLD_STEP_DECIMALS = 6
COST_DECIMALS = 2


def decision_threshold_grid() -> np.ndarray:
    """Return the configured ascending threshold grid from min to max."""
    step = config.DECISION_THRESHOLD_STEP
    lower = config.DECISION_THRESHOLD_MIN
    upper = config.DECISION_THRESHOLD_MAX
    if step <= 0 or upper <= lower:
        raise ValueError("Threshold grid settings must have step > 0 and max > min")
    count = int(round((upper - lower) / step)) + 1
    grid = np.linspace(lower, upper, count)
    return np.round(grid, THRESHOLD_STEP_DECIMALS)


def model_decision_codes(
    scores: Any, t_review: float, t_block: float
) -> np.ndarray:
    """Return severity codes 0/1/2 for model scores at two thresholds.

    Score >= ``t_block`` gives Block (2), >= ``t_review`` gives Review (1),
    otherwise Approve (0). ``t_review`` must be strictly below ``t_block``.
    """
    if t_block <= t_review:
        raise ValueError("t_block must be strictly greater than t_review")
    raw_scores = np.asarray(scores, dtype=float)
    codes = np.zeros(raw_scores.shape[0], dtype=np.int8)
    codes[raw_scores >= t_review] = 1
    codes[raw_scores >= t_block] = 2
    return codes


def combine_decision_codes(
    model_codes: Any, rule_codes: Any
) -> np.ndarray:
    """Return the more severe code per row (rules can only escalate)."""
    model_array = np.asarray(model_codes, dtype=np.int8)
    rule_array = np.asarray(rule_codes, dtype=np.int8)
    if model_array.shape != rule_array.shape:
        raise ValueError("Model and rule decision codes must have the same shape")
    return np.maximum(model_array, rule_array)


def evaluate_rules_frame(
    frame: pd.DataFrame,
) -> tuple[list[list[RuleHit]], np.ndarray]:
    """Evaluate all rules for each row and return hits and severity codes.

    Time features (such as ``is_night``) are derived from the timestamp when
    they are not already present in ``frame``. This keeps the rules usable on
    raw-plus-history frames from validation, test, ``predict.py`` and the app.
    """
    rule_frame = frame.copy()
    missing_time_columns = [
        column for column in TIME_FEATURES if column not in rule_frame.columns
    ]
    if missing_time_columns:
        if "timestamp" not in rule_frame.columns:
            raise ValueError(
                "Rule frame needs a timestamp column or precomputed time features"
            )
        time_features = compute_time_features(rule_frame)
        for column in missing_time_columns:
            rule_frame[column] = time_features[column]
    all_hits: list[list[RuleHit]] = []
    codes = np.zeros(len(rule_frame), dtype=np.int8)
    for position, record in enumerate(rule_frame.to_dict(orient="records")):
        hits = rules.evaluate_rules(record)
        all_hits.append(hits)
        action = rules.rules_action(hits)
        codes[position] = rules.action_code(action)
    return all_hits, codes


def count_rule_hits(
    hits_by_row: list[list[RuleHit]],
) -> dict[str, int]:
    """Count how many rows fired each rule ID."""
    counts = {rule_id: 0 for rule_id in rules.RULE_DEFINITIONS}
    for row_hits in hits_by_row:
        for hit in row_hits:
            counts[hit.rule_id] = counts.get(hit.rule_id, 0) + 1
    return counts


def _cost_lookup(
    y_true: Any,
    amounts: Any,
    cost_fraud_review: float,
    cost_legit_review: float,
    cost_legit_block: float,
) -> np.ndarray:
    """Return a (3, n_rows) cost table indexed by decision code 0/1/2."""
    y = np.asarray(y_true, dtype=int)
    amount_values = np.asarray(amounts, dtype=float)
    if y.shape != amount_values.shape:
        raise ValueError("y_true and amounts must have the same length")
    fraud = y == 1
    legitimate = ~fraud
    lookup = np.zeros((3, y.shape[0]), dtype=float)
    lookup[0, fraud] = amount_values[fraud]
    lookup[0, legitimate] = config.COST_LEGIT_APPROVED_PKR
    lookup[1, fraud] = float(cost_fraud_review)
    lookup[1, legitimate] = float(cost_legit_review)
    lookup[2, fraud] = config.COST_FRAUD_BLOCKED_PKR
    lookup[2, legitimate] = float(cost_legit_block)
    return lookup


def decision_costs(
    y_true: Any,
    amounts: Any,
    decision_codes: Any,
    cost_fraud_review: float | None = None,
    cost_legit_review: float | None = None,
    cost_legit_block: float | None = None,
) -> np.ndarray:
    """Return the cost in PKR for each row's final decision code."""
    fraud_review = (
        config.COST_FRAUD_REVIEW_PKR
        if cost_fraud_review is None
        else float(cost_fraud_review)
    )
    legit_review = (
        config.COST_LEGIT_REVIEW_PKR
        if cost_legit_review is None
        else float(cost_legit_review)
    )
    legit_block = (
        config.COST_LEGIT_BLOCKED_PKR
        if cost_legit_block is None
        else float(cost_legit_block)
    )
    codes = np.asarray(decision_codes, dtype=int)
    lookup = _cost_lookup(
        y_true,
        amounts,
        fraud_review,
        legit_review,
        legit_block,
    )
    if codes.shape[0] != lookup.shape[1]:
        raise ValueError("y_true, amounts and decision_codes must have equal length")
    if not np.isin(codes, [0, 1, 2]).all():
        raise ValueError("Decision codes must be 0 (Approve), 1 (Review) or 2 (Block)")
    row_indices = np.arange(codes.shape[0])
    return lookup[codes, row_indices]


def total_decision_cost(
    y_true: Any,
    amounts: Any,
    decision_codes: Any,
    cost_fraud_review: float | None = None,
    cost_legit_review: float | None = None,
    cost_legit_block: float | None = None,
) -> float:
    """Return the total cost in PKR for a vector of decision codes."""
    row_costs = decision_costs(
        y_true,
        amounts,
        decision_codes,
        cost_fraud_review=cost_fraud_review,
        cost_legit_review=cost_legit_review,
        cost_legit_block=cost_legit_block,
    )
    return float(row_costs.sum())


def decision_summary(
    y_true: Any,
    amounts: Any,
    decision_codes: Any,
    cost_fraud_review: float | None = None,
    cost_legit_review: float | None = None,
    cost_legit_block: float | None = None,
) -> dict[str, Any]:
    """Summarise counts, rates, flagged metrics and cost for decisions."""
    y = np.asarray(y_true, dtype=int)
    codes = np.asarray(decision_codes, dtype=int)
    if y.shape != codes.shape:
        raise ValueError("y_true and decision_codes must have the same length")
    total_rows = int(y.shape[0])
    flagged = (codes > 0).astype(int)
    flag_metrics = evaluate.binary_metrics_from_predictions(y, flagged)
    approve_mask = codes == 0
    review_mask = codes == 1
    block_mask = codes == 2
    fraud_mask = y == 1
    legit_mask = ~fraud_mask
    total_cost = total_decision_cost(
        y,
        amounts,
        codes,
        cost_fraud_review=cost_fraud_review,
        cost_legit_review=cost_legit_review,
        cost_legit_block=cost_legit_block,
    )
    return {
        "total_cost_pkr": round(total_cost, COST_DECIMALS),
        "precision": round(float(flag_metrics["precision"]), config.METRIC_DECIMALS),
        "recall": round(float(flag_metrics["recall"]), config.METRIC_DECIMALS),
        "f1": round(float(flag_metrics["f1"]), config.METRIC_DECIMALS),
        "approve_count": int(approve_mask.sum()),
        "review_count": int(review_mask.sum()),
        "block_count": int(block_mask.sum()),
        "review_rate": round(
            float(review_mask.mean()) if total_rows else 0.0,
            config.METRIC_DECIMALS,
        ),
        "block_rate": round(
            float(block_mask.mean()) if total_rows else 0.0,
            config.METRIC_DECIMALS,
        ),
        "flagged_rate": round(
            float(flagged.mean()) if total_rows else 0.0,
            config.METRIC_DECIMALS,
        ),
        "fraud_approved": int((fraud_mask & approve_mask).sum()),
        "fraud_reviewed": int((fraud_mask & review_mask).sum()),
        "fraud_blocked": int((fraud_mask & block_mask).sum()),
        "legit_approved": int((legit_mask & approve_mask).sum()),
        "legit_reviewed": int((legit_mask & review_mask).sum()),
        "legit_blocked": int((legit_mask & block_mask).sum()),
    }


def search_decision_thresholds(
    y_true: Any,
    amounts: Any,
    scores: Any,
    rule_codes: Any | None = None,
    cost_fraud_review: float | None = None,
    cost_legit_review: float | None = None,
    cost_legit_block: float | None = None,
    threshold_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Grid-search ``t_review < t_block`` to minimise total cost.

    When ``rule_codes`` is supplied the cost is for the combined system, where
    the final code is the more severe of the model and rule decisions. Without
    it the cost is for the model-only system. Ties on equal cost prefer fewer
    flagged rows, then lower thresholds.
    """
    y = np.asarray(y_true, dtype=int)
    amount_values = np.asarray(amounts, dtype=float)
    raw_scores = np.asarray(scores, dtype=float)
    if not (y.shape == amount_values.shape == raw_scores.shape):
        raise ValueError("y_true, amounts and scores must have equal length")
    if y.shape[0] == 0:
        raise ValueError("Cannot search thresholds on an empty dataset")
    rule_array = (
        None
        if rule_codes is None
        else np.asarray(rule_codes, dtype=np.int8)
    )
    if rule_array is not None and rule_array.shape != y.shape:
        raise ValueError("rule_codes must have the same length as y_true")
    if rule_array is not None and not np.isin(rule_array, [0, 1, 2]).all():
        raise ValueError("rule_codes must contain only 0, 1 or 2")

    fraud_review = (
        config.COST_FRAUD_REVIEW_PKR
        if cost_fraud_review is None
        else float(cost_fraud_review)
    )
    legit_review = (
        config.COST_LEGIT_REVIEW_PKR
        if cost_legit_review is None
        else float(cost_legit_review)
    )
    legit_block = (
        config.COST_LEGIT_BLOCKED_PKR
        if cost_legit_block is None
        else float(cost_legit_block)
    )
    lookup = _cost_lookup(
        y,
        amount_values,
        fraud_review,
        legit_review,
        legit_block,
    )
    row_indices = np.arange(y.shape[0])
    grid = decision_threshold_grid() if threshold_grid is None else np.asarray(
        threshold_grid, dtype=float
    )
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("threshold_grid must be a strictly ascending 1D array")

    best_key: tuple[float, int, float, float] | None = None
    best_t_review = float(grid[0])
    best_t_block = float(grid[1])

    for review_position in range(grid.size - 1):
        t_review = float(grid[review_position])
        at_least_review = raw_scores >= t_review
        block_candidates = grid[review_position + 1 :]
        for t_block_raw in block_candidates:
            t_block = float(t_block_raw)
            model_codes = at_least_review.astype(np.int8)
            model_codes[raw_scores >= t_block] = 2
            final_codes = (
                model_codes
                if rule_array is None
                else np.maximum(model_codes, rule_array)
            )
            total_cost = float(lookup[final_codes, row_indices].sum())
            flagged_count = int(np.count_nonzero(final_codes))
            candidate_key = (
                round(total_cost, 6),
                flagged_count,
                round(t_review, THRESHOLD_STEP_DECIMALS),
                round(t_block, THRESHOLD_STEP_DECIMALS),
            )
            if best_key is None or candidate_key < best_key:
                best_key = candidate_key
                best_t_review = t_review
                best_t_block = t_block

    final_codes = model_decision_codes(raw_scores, best_t_review, best_t_block)
    if rule_array is not None:
        final_codes = combine_decision_codes(final_codes, rule_array)
    summary = decision_summary(
        y,
        amount_values,
        final_codes,
        cost_fraud_review=fraud_review,
        cost_legit_review=legit_review,
        cost_legit_block=legit_block,
    )
    result: dict[str, Any] = {
        "t_review": round(best_t_review, config.THRESHOLD_DECIMALS),
        "t_block": round(best_t_block, config.THRESHOLD_DECIMALS),
        "uses_rules": rule_array is not None,
        "cost_fraud_review_pkr": fraud_review,
        "cost_legit_review_pkr": legit_review,
        "cost_legit_block_pkr": legit_block,
    }
    result.update(summary)
    return result


def _format_system_row(
    system: str,
    summary: dict[str, Any],
    t_review: float | str,
    t_block: float | str,
) -> dict[str, Any]:
    """Build one comparison row for a decision system."""
    return {
        "system": system,
        "t_review": t_review,
        "t_block": t_block,
        "total_cost_pkr": summary["total_cost_pkr"],
        "precision_flagged": summary["precision"],
        "recall_flagged": summary["recall"],
        "f1_flagged": summary["f1"],
        "approve_count": summary["approve_count"],
        "review_count": summary["review_count"],
        "block_count": summary["block_count"],
        "review_rate": summary["review_rate"],
        "block_rate": summary["block_rate"],
        "flagged_rate": summary["flagged_rate"],
        "fraud_approved": summary["fraud_approved"],
        "fraud_reviewed": summary["fraud_reviewed"],
        "fraud_blocked": summary["fraud_blocked"],
        "legit_approved": summary["legit_approved"],
        "legit_reviewed": summary["legit_reviewed"],
        "legit_blocked": summary["legit_blocked"],
    }


def build_system_comparison(
    y_true: Any,
    amounts: Any,
    model_scores: Any,
    rule_codes: Any,
    model_only_result: dict[str, Any],
    combined_result: dict[str, Any],
    cost_fraud_review: float | None = None,
    cost_legit_review: float | None = None,
    cost_legit_block: float | None = None,
) -> pd.DataFrame:
    """Compare approve-all, rules-only, model-only and model+rules systems."""
    y = np.asarray(y_true, dtype=int)
    codes_rule = np.asarray(rule_codes, dtype=np.int8)
    model_scores_array = np.asarray(model_scores, dtype=float)
    review_only_codes = model_decision_codes(
        model_scores_array,
        float(model_only_result["t_review"]),
        float(model_only_result["t_block"]),
    )
    combined_codes = combine_decision_codes(
        model_decision_codes(
            model_scores_array,
            float(combined_result["t_review"]),
            float(combined_result["t_block"]),
        ),
        codes_rule,
    )
    cost_arguments = {
        "cost_fraud_review": cost_fraud_review,
        "cost_legit_review": cost_legit_review,
        "cost_legit_block": cost_legit_block,
    }
    rows = [
        _format_system_row(
            "Approve everything",
            decision_summary(
                y,
                amounts,
                np.zeros(y.shape[0], dtype=np.int8),
                **cost_arguments,
            ),
            "n/a",
            "n/a",
        ),
        _format_system_row(
            "Rules only",
            decision_summary(y, amounts, codes_rule, **cost_arguments),
            "n/a",
            "n/a",
        ),
        _format_system_row(
            "Model only",
            decision_summary(y, amounts, review_only_codes, **cost_arguments),
            model_only_result["t_review"],
            model_only_result["t_block"],
        ),
        _format_system_row(
            "Model + rules",
            decision_summary(y, amounts, combined_codes, **cost_arguments),
            combined_result["t_review"],
            combined_result["t_block"],
        ),
    ]
    return pd.DataFrame(rows)


def build_review_cost_sensitivity(
    y_true: Any,
    amounts: Any,
    model_scores: Any,
    rule_codes: Any,
    review_costs: list[float] | None = None,
) -> pd.DataFrame:
    """Re-search combined thresholds for each review cost assumption."""
    costs = (
        config.REVIEW_COST_SENSITIVITY_PKR
        if review_costs is None
        else review_costs
    )
    rows: list[dict[str, Any]] = []
    for review_cost in costs:
        result = search_decision_thresholds(
            y_true,
            amounts,
            model_scores,
            rule_codes=rule_codes,
            cost_fraud_review=float(review_cost),
            cost_legit_review=float(review_cost),
            cost_legit_block=config.COST_LEGIT_BLOCKED_PKR,
        )
        rows.append(
            {
                "review_cost_pkr": float(review_cost),
                "t_review": result["t_review"],
                "t_block": result["t_block"],
                "total_cost_pkr": result["total_cost_pkr"],
                "precision_flagged": result["precision"],
                "recall_flagged": result["recall"],
                "f1_flagged": result["f1"],
                "review_count": result["review_count"],
                "block_count": result["block_count"],
                "review_rate": result["review_rate"],
                "block_rate": result["block_rate"],
                "flagged_rate": result["flagged_rate"],
                "fraud_approved": result["fraud_approved"],
                "fraud_reviewed": result["fraud_reviewed"],
                "fraud_blocked": result["fraud_blocked"],
                "legit_reviewed": result["legit_reviewed"],
                "legit_blocked": result["legit_blocked"],
            }
        )
    return pd.DataFrame(rows)


def plot_cost_vs_threshold(
    y_true: Any,
    amounts: Any,
    model_scores: Any,
    rule_codes: Any,
    t_review: float,
    t_block: float,
    output_path: Path,
) -> None:
    """Plot validation cost against t_review and t_block (combined system)."""
    plt.switch_backend("Agg")
    grid = decision_threshold_grid()
    review_thresholds = grid[grid < t_block]
    block_thresholds = grid[grid > t_review]
    review_costs = []
    for candidate in review_thresholds:
        codes = combine_decision_codes(
            model_decision_codes(model_scores, float(candidate), t_block),
            rule_codes,
        )
        review_costs.append(total_decision_cost(y_true, amounts, codes))
    block_costs = []
    for candidate in block_thresholds:
        codes = combine_decision_codes(
            model_decision_codes(model_scores, t_review, float(candidate)),
            rule_codes,
        )
        block_costs.append(total_decision_cost(y_true, amounts, codes))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(review_thresholds, review_costs, linewidth=1.6, color="#1f77b4")
    axes[0].axvline(
        t_review,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label=f"Chosen t_review = {t_review:.2f}",
    )
    axes[0].set_xlabel("t_review (block threshold fixed)")
    axes[0].set_ylabel("Total validation cost (PKR)")
    axes[0].set_title("Cost vs t_review")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(block_thresholds, block_costs, linewidth=1.6, color="#2ca02c")
    axes[1].axvline(
        t_block,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label=f"Chosen t_block = {t_block:.2f}",
    )
    axes[1].set_xlabel("t_block (review threshold fixed)")
    axes[1].set_ylabel("Total validation cost (PKR)")
    axes[1].set_title("Cost vs t_block")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    figure.suptitle(
        f"Validation cost of model + rules (t_review={t_review:.2f}, "
        f"t_block={t_block:.2f})"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def clean_hyperparameters(raw_parameters: dict[str, Any]) -> dict[str, Any]:
    """Strip the ``model__`` prefix from GridSearchCV parameter names."""
    cleaned: dict[str, Any] = {}
    for key, value in raw_parameters.items():
        cleaned[key.split("__", 1)[1] if "__" in key else key] = value
    return cleaned


def _relative_path(path: Path) -> str:
    """Return a project-relative path string when possible."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the decision threshold search."""
    parser = argparse.ArgumentParser(
        description=(
            "Search decision thresholds on validation data, compare decision "
            "systems and freeze the chosen model and thresholds."
        )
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
        help="Directory for validation result tables.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=config.FIGURES_DIR,
        help="Directory for validation cost plot.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=config.MODELS_DIR,
        help="Directory for frozen model and thresholds.",
    )
    return parser.parse_args(argv)


def freeze_decision_system(
    input_path: Path,
    results_dir: Path,
    figures_dir: Path,
    models_dir: Path,
) -> dict[str, Any]:
    """Tune decisions on validation, freeze artifacts, and save cost outputs."""
    from src.train import load_raw_dataset

    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    models_dir = Path(models_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    hyperparameters_path = results_dir / "validation_hyperparameters.csv"
    metadata_path = results_dir / "validation_metadata.json"
    if not hyperparameters_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Validation study outputs are missing. Run `python -m src.train` first."
        )
    hyperparameters_frame = pd.read_csv(hyperparameters_path)
    imbalance_label = "none" if config.FINAL_CLASS_WEIGHT is None else str(
        config.FINAL_CLASS_WEIGHT
    )
    matching = hyperparameters_frame[
        (hyperparameters_frame["model"] == config.FINAL_MODEL_NAME)
        & (hyperparameters_frame["imbalance_method"] == imbalance_label)
    ]
    if matching.empty:
        raise ValueError(
            f"No validation hyperparameters found for {config.FINAL_MODEL_NAME} "
            f"({imbalance_label})"
        )
    raw_parameters = json.loads(str(matching.iloc[0]["best_params"]))
    hyperparameters = clean_hyperparameters(raw_parameters)

    raw = load_raw_dataset(Path(input_path))
    history_snapshot = pipeline.build_history_snapshot(raw)
    model_frame = pipeline.build_model_frame(raw)
    train_frame, validation_frame, _test_frame = pipeline.split_model_frame(
        model_frame, seed=config.SEED
    )
    train_features, train_target = pipeline.split_features_target(train_frame)
    validation_features, validation_target = pipeline.split_features_target(
        validation_frame
    )

    estimator = pipeline.make_supervised_estimator(
        config.FINAL_MODEL_NAME, config.FINAL_CLASS_WEIGHT
    )
    estimator.set_params(**hyperparameters)
    final_pipeline = pipeline.make_model_pipeline(estimator)
    final_pipeline.fit(train_features, train_target)
    validation_scores = evaluate.positive_class_scores(
        final_pipeline, validation_features
    )
    validation_hits, validation_rule_codes = evaluate_rules_frame(
        validation_features
    )
    validation_amounts = validation_frame["amount"].to_numpy(dtype=float)
    validation_y = validation_target.to_numpy(dtype=int)

    model_only_result = search_decision_thresholds(
        validation_y,
        validation_amounts,
        validation_scores,
        rule_codes=None,
    )
    combined_result = search_decision_thresholds(
        validation_y,
        validation_amounts,
        validation_scores,
        rule_codes=validation_rule_codes,
    )
    comparison = build_system_comparison(
        validation_y,
        validation_amounts,
        validation_scores,
        validation_rule_codes,
        model_only_result,
        combined_result,
    )
    comparison.to_csv(
        results_dir / "validation_decision_comparison.csv", index=False
    )
    sensitivity = build_review_cost_sensitivity(
        validation_y,
        validation_amounts,
        validation_scores,
        validation_rule_codes,
    )
    sensitivity.to_csv(results_dir / "review_cost_sensitivity.csv", index=False)
    validation_rule_counts = count_rule_hits(validation_hits)
    pd.DataFrame(
        [
            {
                "rule_id": rule_id,
                "definition": rules.RULE_DEFINITIONS[rule_id].condition,
                "action": rules.RULE_DEFINITIONS[rule_id].action,
                "validation_hits": hit_count,
            }
            for rule_id, hit_count in validation_rule_counts.items()
        ]
    ).to_csv(results_dir / "validation_rule_hit_counts.csv", index=False)

    t_review = float(combined_result["t_review"])
    t_block = float(combined_result["t_block"])
    model_path = models_dir / Path(config.FINAL_MODEL_PATH).name
    thresholds_path = models_dir / Path(config.DECISION_THRESHOLDS_PATH).name
    history_snapshot_path = models_dir / Path(config.HISTORY_SNAPSHOT_PATH).name
    joblib.dump(final_pipeline, model_path)
    history_snapshot.to_csv(history_snapshot_path, index=False)

    frozen = {
        "phase": "Phase 4 frozen decision system (before test evaluation)",
        "experiment": config.EXPERIMENT_A_NAME,
        "seed": config.SEED,
        "model_name": config.FINAL_MODEL_NAME,
        "class_weight": config.FINAL_CLASS_WEIGHT,
        "imbalance_method": imbalance_label,
        "hyperparameters": hyperparameters,
        "hyperparameters_source": _relative_path(hyperparameters_path),
        "model_artifact": _relative_path(model_path),
        "history_snapshot_artifact": _relative_path(history_snapshot_path),
        "history_snapshot_columns": list(pipeline.HISTORY_SNAPSHOT_COLUMNS),
        "history_snapshot_rows": int(len(history_snapshot)),
        "t_review": t_review,
        "t_block": t_block,
        "model_only_validation_thresholds": {
            "t_review": float(model_only_result["t_review"]),
            "t_block": float(model_only_result["t_block"]),
        },
        "threshold_selection": (
            "Grid search on validation split minimising total cost of "
            "model + rules (t_review < t_block, tie-break fewer flags then lower "
            "thresholds)"
        ),
        "cost_assumptions_pkr": {
            "fraud_approved": "transaction amount",
            "fraud_review": config.COST_FRAUD_REVIEW_PKR,
            "fraud_blocked": config.COST_FRAUD_BLOCKED_PKR,
            "legit_approved": config.COST_LEGIT_APPROVED_PKR,
            "legit_review": config.COST_LEGIT_REVIEW_PKR,
            "legit_blocked": config.COST_LEGIT_BLOCKED_PKR,
            "review_cost_sensitivity": config.REVIEW_COST_SENSITIVITY_PKR,
        },
        "rule_thresholds": {
            "R01_min_txn_count_10min": config.RULE_R01_MIN_TXN_COUNT_10MIN,
            "R02_amount_to_cust_avg_gt": config.RULE_R02_AMOUNT_TO_CUST_AVG_MAX,
            "R03_night_amount_min_pkr": config.RULE_R03_NIGHT_AMOUNT_MIN_PKR,
            "R04_amount_to_cust_avg_gt": config.RULE_R04_AMOUNT_TO_CUST_AVG_MAX,
            "R06_failed_pin_min": config.RULE_R06_FAILED_PIN_MIN,
            "R07_distinct_senders_min": config.RULE_R07_DISTINCT_SENDERS_MIN,
            "R08_account_age_days_lt": config.RULE_R08_ACCOUNT_AGE_DAYS_MAX,
            "R08_amount_min_pkr": config.RULE_R08_AMOUNT_MIN_PKR,
            "R09_amount_to_balance_min": config.RULE_R09_AMOUNT_TO_BALANCE_MIN,
        },
        "validation_split": {
            "rows": int(len(validation_frame)),
            "fraud_rows": int(validation_y.sum()),
        },
        "validation_rule_rows_with_any_hit": int(
            sum(1 for hits in validation_hits if hits)
        ),
        "validation_rule_hit_counts": validation_rule_counts,
        "validation_combined_cost_pkr": combined_result["total_cost_pkr"],
        "validation_model_only_cost_pkr": model_only_result["total_cost_pkr"],
        "frozen_before_test": True,
    }
    with open(thresholds_path, "w", encoding="utf-8") as handle:
        json.dump(frozen, handle, indent=2)

    plot_cost_vs_threshold(
        validation_y,
        validation_amounts,
        validation_scores,
        validation_rule_codes,
        t_review,
        t_block,
        figures_dir / "validation_cost_vs_threshold.png",
    )

    print(
        f"Frozen {config.FINAL_MODEL_NAME} ({imbalance_label}) with "
        f"parameters {hyperparameters}"
    )
    print(
        "Validation decision system comparison (cost assumptions: review PKR 100, "
        "legitimate block PKR 500, missed fraud = amount):"
    )
    print(comparison.to_string(index=False))
    print(f"Chosen model + rules thresholds: t_review={t_review:.2f}, t_block={t_block:.2f}")
    print("Review-cost sensitivity (combined system re-optimised on validation):")
    print(sensitivity.to_string(index=False))
    print(
        "Wrote "
        f"{model_path}, {thresholds_path}, {history_snapshot_path}, "
        f"{results_dir / 'validation_decision_comparison.csv'}, "
        f"{results_dir / 'review_cost_sensitivity.csv'}, "
        f"{results_dir / 'validation_rule_hit_counts.csv'}, "
        f"{figures_dir / 'validation_cost_vs_threshold.png'}"
    )
    return {
        "frozen": frozen,
        "comparison": comparison,
        "sensitivity": sensitivity,
        "model_path": model_path,
        "thresholds_path": thresholds_path,
        "history_snapshot_path": history_snapshot_path,
    }


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for the decision analysis and freezing."""
    args = parse_args(argv)
    freeze_decision_system(
        args.input, args.results_dir, args.figures_dir, args.models_dir
    )


if __name__ == "__main__":
    main()
