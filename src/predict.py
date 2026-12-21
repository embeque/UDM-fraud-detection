"""Score new mobile-wallet transactions and write Approve/Review/Block decisions.

Usage::

    python -m src.predict --input new.csv --output decisions.csv

The input CSV must contain the raw transaction columns without the label columns
``is_fraud`` and ``fraud_pattern``. Every input row is validated, its causal
history features are computed by merging the saved label-free history snapshot
with the new rows in timestamp order, and the frozen model and rules are applied
by the same shared logic used during evaluation. Output rows keep the original
input order and carry the model score, final decision, fired rule IDs and a
plain-English reason (including for approved rows).

Cold start: if the snapshot has no earlier transactions for a customer or
receiver, trailing counts start at zero, prior-average features stay missing and
are imputed by the model pipeline, and rules that need those features do not
fire. Re-scoring a transaction whose ``transaction_id`` is already in the
snapshot replaces that snapshot row in place, so history is not counted twice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import config, decision, evaluate, pipeline, rules
from src.features import HISTORY_REQUIRED_COLUMNS, compute_history_features
from src.generator import RAW_COLUMNS
from src.rules import RuleHit

PREDICTION_INPUT_COLUMNS = [
    column for column in RAW_COLUMNS if column not in config.LABEL_COLUMNS
]
NUMERIC_INPUT_COLUMNS = [
    "amount",
    "balance_before",
    "failed_pin_attempts",
    "account_age_days",
]
BOOLEAN_INPUT_COLUMNS = ["is_new_device", "is_new_receiver"]
CATEGORICAL_INPUT_COLUMNS = ["txn_type", "channel", "city", "kyc_level"]
IDENTIFIER_INPUT_COLUMNS = [
    "transaction_id",
    "customer_id",
    "receiver_id",
    "device_id",
]
WHOLE_NUMBER_COLUMNS = ["failed_pin_attempts", "account_age_days"]
NON_NEGATIVE_COLUMNS = ["balance_before", "failed_pin_attempts", "account_age_days"]
ALLOWED_CATEGORIES = {
    "txn_type": config.TXN_TYPES,
    "channel": config.CHANNELS,
    "city": config.CITIES,
    "kyc_level": config.KYC_LEVELS,
}
OPTIONAL_CATEGORICAL_COLUMNS = {"channel", "city"}
TRUE_TEXT_VALUES = {"true", "1", "yes", "t", "y"}
FALSE_TEXT_VALUES = {"false", "0", "no", "f", "n"}


class PredictionInputError(ValueError):
    """Raised when prediction input columns or values are invalid."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for scoring a CSV of new transactions."""
    parser = argparse.ArgumentParser(
        description=(
            "Score new mobile-wallet transactions with the frozen model and "
            "rules, writing decisions in the original input order."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV of new raw transactions without is_fraud or fraud_pattern.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path for the decisions CSV.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=config.FINAL_MODEL_PATH,
        help="Path to the frozen model pipeline joblib file.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=config.DECISION_THRESHOLDS_PATH,
        help="Path to the frozen thresholds JSON file.",
    )
    parser.add_argument(
        "--history-snapshot",
        type=Path,
        default=config.HISTORY_SNAPSHOT_PATH,
        help="Path to the label-free history snapshot CSV.",
    )
    return parser.parse_args(argv)


def _parse_boolean_column(series: pd.Series, column: str) -> pd.Series:
    """Parse a boolean input column or raise a clear validation error."""
    parsed: list[bool] = []
    for position, value in enumerate(series):
        if isinstance(value, (bool, np.bool_)):
            parsed.append(bool(value))
            continue
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            raise PredictionInputError(
                f"Column '{column}' row {position + 1} must be boolean "
                "(True/False); found a missing value."
            )
        if isinstance(value, (int, float, np.integer, np.floating)):
            if value == 1:
                parsed.append(True)
                continue
            if value == 0:
                parsed.append(False)
                continue
        text = str(value).strip().lower()
        if text in TRUE_TEXT_VALUES:
            parsed.append(True)
        elif text in FALSE_TEXT_VALUES:
            parsed.append(False)
        else:
            raise PredictionInputError(
                f"Column '{column}' row {position + 1} must be boolean "
                f"(True/False); found {value!r}."
            )
    return pd.Series(parsed, index=series.index, dtype=bool)


def _validate_identifiers(frame: pd.DataFrame, column: str) -> pd.Series:
    """Validate a required identifier column and return it as strings."""
    series = frame[column]
    if series.isna().any():
        raise PredictionInputError(
            f"Column '{column}' contains missing values; identifiers are required."
        )
    text = series.astype(str)
    if text.str.strip().eq("").any():
        raise PredictionInputError(
            f"Column '{column}' contains empty values; identifiers are required."
        )
    return text


def validate_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate raw prediction columns and types and return a clean copy.

    Required input columns are the raw transaction columns without the labels.
    Missing columns, label columns, unexpected columns, duplicate transaction
    IDs, invalid timestamps, non-numeric values, non-boolean flags and unknown
    categories all raise ``PredictionInputError`` with a clear message.
    """
    if not isinstance(frame, pd.DataFrame):
        raise PredictionInputError("Prediction input must be a pandas DataFrame.")
    if frame.empty:
        raise PredictionInputError("Prediction input has no transaction rows.")
    if frame.columns.duplicated().any():
        duplicate_columns = frame.columns[frame.columns.duplicated()].tolist()
        raise PredictionInputError(
            "Prediction input has duplicate columns: "
            + ", ".join(map(str, duplicate_columns))
        )

    frame = frame.copy()
    frame.columns = [str(column) for column in frame.columns]

    label_present = [
        column for column in config.LABEL_COLUMNS if column in frame.columns
    ]
    if label_present:
        raise PredictionInputError(
            "Prediction input must not contain label columns: "
            + ", ".join(label_present)
        )
    missing = [
        column
        for column in PREDICTION_INPUT_COLUMNS
        if column not in frame.columns
    ]
    if missing:
        raise PredictionInputError(
            "Prediction input is missing required columns: " + ", ".join(missing)
        )
    unexpected = [
        column
        for column in frame.columns
        if column not in PREDICTION_INPUT_COLUMNS
    ]
    if unexpected:
        raise PredictionInputError(
            "Prediction input has unexpected columns: " + ", ".join(unexpected)
        )

    validated = frame[PREDICTION_INPUT_COLUMNS].copy()

    for column in IDENTIFIER_INPUT_COLUMNS:
        validated[column] = _validate_identifiers(validated, column)
    if validated["transaction_id"].duplicated().any():
        duplicate_id = validated.loc[
            validated["transaction_id"].duplicated(), "transaction_id"
        ].iloc[0]
        raise PredictionInputError(
            f"Prediction input has duplicate transaction_id: {duplicate_id}"
        )

    timestamps = pd.to_datetime(
        validated["timestamp"], errors="coerce", format="mixed"
    )
    if timestamps.isna().any():
        bad_position = int(np.flatnonzero(timestamps.isna().to_numpy())[0])
        bad_value = validated["timestamp"].iloc[bad_position]
        raise PredictionInputError(
            "Column 'timestamp' must contain valid datetimes; "
            f"row {bad_position + 1} has {bad_value!r}."
        )
    validated["timestamp"] = timestamps

    for column in NUMERIC_INPUT_COLUMNS:
        numeric = pd.to_numeric(validated[column], errors="coerce")
        if numeric.isna().any():
            bad_position = int(np.flatnonzero(numeric.isna().to_numpy())[0])
            bad_value = validated[column].iloc[bad_position]
            raise PredictionInputError(
                f"Column '{column}' must be numeric; "
                f"row {bad_position + 1} has {bad_value!r}."
            )
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise PredictionInputError(
                f"Column '{column}' must contain finite numeric values."
            )
        if column in WHOLE_NUMBER_COLUMNS and not np.all(values == np.floor(values)):
            raise PredictionInputError(
                f"Column '{column}' must contain whole numbers."
            )
        if column == "amount" and not np.all(values > 0):
            raise PredictionInputError(
                "Column 'amount' must be positive for every transaction."
            )
        if column in NON_NEGATIVE_COLUMNS and not np.all(values >= 0):
            raise PredictionInputError(
                f"Column '{column}' must be zero or positive."
            )
        validated[column] = numeric

    for column in BOOLEAN_INPUT_COLUMNS:
        validated[column] = _parse_boolean_column(validated[column], column)

    for column in CATEGORICAL_INPUT_COLUMNS:
        series = validated[column]
        if column in OPTIONAL_CATEGORICAL_COLUMNS:
            missing_values = series.isna()
        else:
            missing_values = pd.Series(False, index=series.index)
            if series.isna().any():
                raise PredictionInputError(
                    f"Column '{column}' contains missing values."
                )
        allowed = set(ALLOWED_CATEGORIES[column])
        text = series.astype(str)
        invalid_mask = ~missing_values & ~text.isin(allowed)
        if invalid_mask.any():
            bad_position = int(np.flatnonzero(invalid_mask.to_numpy())[0])
            bad_value = series.iloc[bad_position]
            raise PredictionInputError(
                f"Column '{column}' has unknown value {bad_value!r} at row "
                f"{bad_position + 1}; allowed values: "
                + ", ".join(sorted(allowed))
            )
        validated[column] = series.astype(object)

    return validated.reset_index(drop=True)


def read_prediction_csv(path: Path) -> pd.DataFrame:
    """Read a prediction CSV with identifier columns kept as strings."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prediction input file not found: {path}")
    string_columns = {
        column: str
        for column in IDENTIFIER_INPUT_COLUMNS + CATEGORICAL_INPUT_COLUMNS
    }
    try:
        return pd.read_csv(path, dtype=string_columns)
    except pd.errors.EmptyDataError as exc:
        raise PredictionInputError(
            f"Prediction input CSV is empty: {path}"
        ) from exc


def load_thresholds(path: Path) -> dict[str, Any]:
    """Load and validate the frozen decision thresholds JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen thresholds not found: {path}. Run `python -m src.decision` first."
        )
    with open(path, encoding="utf-8") as handle:
        thresholds = json.load(handle)
    for key in ("t_review", "t_block"):
        if key not in thresholds:
            raise ValueError(f"Frozen thresholds file is missing '{key}'.")
    t_review = float(thresholds["t_review"])
    t_block = float(thresholds["t_block"])
    if t_block <= t_review:
        raise ValueError("Frozen thresholds must satisfy t_block > t_review.")
    thresholds["t_review"] = t_review
    thresholds["t_block"] = t_block
    return thresholds


def load_history_snapshot(
    path: Path = config.HISTORY_SNAPSHOT_PATH,
) -> pd.DataFrame:
    """Load the saved label-free history snapshot and validate its columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"History snapshot not found: {path}. Run `python -m src.decision` first."
        )
    snapshot = pd.read_csv(
        path,
        dtype={"transaction_id": str},
        parse_dates=["timestamp"],
    )
    label_present = [
        column for column in config.LABEL_COLUMNS if column in snapshot.columns
    ]
    if label_present:
        raise PredictionInputError(
            "History snapshot must be label-free; found: "
            + ", ".join(label_present)
        )
    missing = [
        column
        for column in pipeline.HISTORY_SNAPSHOT_COLUMNS
        if column not in snapshot.columns
    ]
    if missing:
        raise PredictionInputError(
            "History snapshot is missing columns: " + ", ".join(missing)
        )
    snapshot = snapshot[pipeline.HISTORY_SNAPSHOT_COLUMNS].copy()
    if len(snapshot) > 0:
        if snapshot["timestamp"].isna().any():
            raise PredictionInputError(
                "History snapshot contains invalid timestamps."
            )
        for column in pipeline.HISTORY_SNAPSHOT_COLUMNS:
            if column != "timestamp" and snapshot[column].isna().any():
                raise PredictionInputError(
                    f"History snapshot column '{column}' contains missing values."
                )
        if snapshot["transaction_id"].duplicated().any():
            raise PredictionInputError(
                "History snapshot contains duplicate transaction_id values."
            )
        for column in ("amount", "balance_before"):
            snapshot[column] = pd.to_numeric(snapshot[column], errors="coerce")
            if snapshot[column].isna().any():
                raise PredictionInputError(
                    f"History snapshot column '{column}' must be numeric."
                )
    snapshot["transaction_id"] = snapshot["transaction_id"].astype(str)
    return snapshot.reset_index(drop=True)


def load_model(path: Path = config.FINAL_MODEL_PATH) -> Any:
    """Load the frozen scikit-learn model pipeline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen model not found: {path}. Run `python -m src.decision` first."
        )
    return joblib.load(path)


def load_scoring_artifacts(
    model_path: Path = config.FINAL_MODEL_PATH,
    thresholds_path: Path = config.DECISION_THRESHOLDS_PATH,
    history_snapshot_path: Path = config.HISTORY_SNAPSHOT_PATH,
) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Load the frozen model, thresholds and history snapshot together."""
    model = load_model(model_path)
    thresholds = load_thresholds(thresholds_path)
    history_snapshot = load_history_snapshot(history_snapshot_path)
    return model, thresholds, history_snapshot


def build_prediction_features(
    input_frame: pd.DataFrame, history_snapshot: pd.DataFrame
) -> pd.DataFrame:
    """Build model input features for new rows using saved past history.

    The validated input rows are merged with the label-free snapshot: a row
    whose ``transaction_id`` is already in the snapshot replaces that snapshot
    row in place (so re-scoring does not double-count), and genuinely new rows
    are appended. History features are then computed once on the time-sorted
    combined frame by the shared causal feature function, and only the input
    rows are returned in their original order.
    """
    label_present = [
        column
        for column in config.LABEL_COLUMNS
        if column in history_snapshot.columns
    ]
    if label_present:
        raise PredictionInputError(
            "History snapshot must be label-free; found: "
            + ", ".join(label_present)
        )
    missing = [
        column
        for column in pipeline.HISTORY_SNAPSHOT_COLUMNS
        if column not in history_snapshot.columns
    ]
    if missing:
        raise PredictionInputError(
            "History snapshot is missing columns: " + ", ".join(missing)
        )

    rows = input_frame.reset_index(drop=True).copy()
    snapshot = history_snapshot[pipeline.HISTORY_SNAPSHOT_COLUMNS].copy()
    snapshot = snapshot.reset_index(drop=True)
    snapshot["transaction_id"] = snapshot["transaction_id"].astype(str)
    snapshot["timestamp"] = pd.to_datetime(snapshot["timestamp"])

    rows["transaction_id"] = rows["transaction_id"].astype(str)
    lookup = rows.set_index("transaction_id", drop=False)
    matched_mask = snapshot["transaction_id"].isin(lookup.index)
    if matched_mask.any():
        matched_ids = snapshot.loc[matched_mask, "transaction_id"]
        for column in HISTORY_REQUIRED_COLUMNS:
            snapshot.loc[matched_mask, column] = matched_ids.map(
                lookup[column]
            ).to_numpy()

    snapshot_ids = set(snapshot["transaction_id"])
    new_rows = rows[~rows["transaction_id"].isin(snapshot_ids)][
        pipeline.HISTORY_SNAPSHOT_COLUMNS
    ].copy()
    combined = pd.concat(
        [snapshot, new_rows],
        ignore_index=True,
    )
    combined_history = compute_history_features(combined)
    positions = {
        transaction_id: position
        for position, transaction_id in enumerate(combined["transaction_id"])
    }
    input_positions = [positions[transaction_id] for transaction_id in rows["transaction_id"]]
    input_history = combined_history.iloc[input_positions].reset_index(drop=True)
    return pipeline.build_prediction_feature_matrix(rows, input_history)


def build_decision_reason(
    score: float,
    model_action: str,
    final_action: str,
    hits: list[RuleHit],
    t_review: float,
    t_block: float,
) -> str:
    """Return a plain-English reason for one decision row.

    The reason gives the model score and its thresholds, every fired rule ID
    with its plain-English text and action, and the final decision (noting when
    rules escalated the model decision).
    """
    score_text = f"{score:.{config.PREDICTION_SCORE_DECIMALS}f}"
    model_text = (
        f"Model score {score_text}: {model_action} "
        f"(t_review={t_review:.2f}, t_block={t_block:.2f})"
    )
    rules_text = rules.rule_reasons_text(hits) if hits else "none"
    reason = (
        f"{model_text}. Rules fired: {rules_text}. "
        f"Final decision: {final_action}"
    )
    if final_action != model_action:
        reason += " (rules escalated model decision)"
    return reason + "."


def score_transactions(
    input_frame: pd.DataFrame,
    model: Any,
    thresholds: dict[str, Any],
    history_snapshot: pd.DataFrame,
) -> pd.DataFrame:
    """Validate, score and decide transactions with frozen model and rules.

    This is the single shared scoring path used by the CLI and later by the
    dashboard. It returns one row per input row in the original input order.
    """
    validated = validate_prediction_frame(input_frame)
    features = build_prediction_features(validated, history_snapshot)
    t_review = float(thresholds["t_review"])
    t_block = float(thresholds["t_block"])
    if t_block <= t_review:
        raise ValueError("Thresholds must satisfy t_block > t_review.")

    raw_scores = evaluate.positive_class_scores(model, features)
    scores = np.round(
        np.asarray(raw_scores, dtype=float), config.PREDICTION_SCORE_DECIMALS
    )
    model_codes = decision.model_decision_codes(
        scores, t_review=t_review, t_block=t_block
    )
    hits_by_row, rule_codes = decision.evaluate_rules_frame(features)
    final_codes = decision.combine_decision_codes(model_codes, rule_codes)
    model_actions = rules.codes_to_labels(model_codes)
    final_actions = rules.codes_to_labels(final_codes)

    output_rows: list[dict[str, Any]] = []
    for position in range(len(validated)):
        score = float(scores[position])
        row_hits = hits_by_row[position]
        output_rows.append(
            {
                "transaction_id": str(validated.loc[position, "transaction_id"]),
                "fraud_score": score,
                "decision": final_actions[position],
                "rules_fired": rules.rules_fired_text(row_hits),
                "reason": build_decision_reason(
                    score=score,
                    model_action=model_actions[position],
                    final_action=final_actions[position],
                    hits=row_hits,
                    t_review=t_review,
                    t_block=t_block,
                ),
            }
        )
    return pd.DataFrame(output_rows, columns=config.PREDICTION_OUTPUT_COLUMNS)


def predict_dataframe(
    input_frame: pd.DataFrame,
    model_path: Path = config.FINAL_MODEL_PATH,
    thresholds_path: Path = config.DECISION_THRESHOLDS_PATH,
    history_snapshot_path: Path = config.HISTORY_SNAPSHOT_PATH,
) -> pd.DataFrame:
    """Load frozen artifacts and score a DataFrame of raw new transactions."""
    model, thresholds, history_snapshot = load_scoring_artifacts(
        model_path=model_path,
        thresholds_path=thresholds_path,
        history_snapshot_path=history_snapshot_path,
    )
    return score_transactions(input_frame, model, thresholds, history_snapshot)


def predict_file(
    input_path: Path,
    output_path: Path,
    model_path: Path = config.FINAL_MODEL_PATH,
    thresholds_path: Path = config.DECISION_THRESHOLDS_PATH,
    history_snapshot_path: Path = config.HISTORY_SNAPSHOT_PATH,
) -> pd.DataFrame:
    """Score a CSV of new transactions and write the decisions CSV."""
    frame = read_prediction_csv(Path(input_path))
    decisions = predict_dataframe(
        frame,
        model_path=model_path,
        thresholds_path=thresholds_path,
        history_snapshot_path=history_snapshot_path,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(output_path, index=False)
    return decisions


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for scoring a CSV of new transactions."""
    args = parse_args(argv)
    try:
        decisions = predict_file(
            args.input,
            args.output,
            model_path=args.model,
            thresholds_path=args.thresholds,
            history_snapshot_path=args.history_snapshot,
        )
    except (PredictionInputError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    decision_counts = decisions["decision"].value_counts()
    rule_rows = int((decisions["rules_fired"] != "none").sum())
    print(f"Scored {len(decisions)} transactions from {args.input}")
    print(
        "Decisions: "
        f"Approve={int(decision_counts.get(rules.APPROVE, 0))}, "
        f"Review={int(decision_counts.get(rules.REVIEW, 0))}, "
        f"Block={int(decision_counts.get(rules.BLOCK, 0))}"
    )
    print(f"Rows with at least one fired rule: {rule_rows}")
    print(
        f"Wrote {args.output} ({len(decisions)} rows, columns: "
        + ", ".join(config.PREDICTION_OUTPUT_COLUMNS)
        + ")"
    )


if __name__ == "__main__":
    main()
