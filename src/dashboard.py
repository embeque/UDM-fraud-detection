"""Streamlit dashboard for mobile-wallet fraud scoring (Level 2, option A).

Run with::

    streamlit run src/dashboard.py

The dashboard has two views: upload a CSV of new transactions or enter one
transaction in a form. Both views call the same shared scoring path as
``src/predict.py`` (``predict.score_transactions``), so feature, rule and
decision logic is never duplicated. Summary charts show flagged transactions
(Review or Block) by hour and by transaction type, and actual fraud as well
when the uploaded CSV includes the optional ``is_fraud`` label column.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config, predict, rules  # noqa: E402

OPTIONAL_LABEL_COLUMN = "is_fraud"
CHART_HOURS = list(range(24))


@dataclass(frozen=True)
class ScoredTransactions:
    """Validated input rows, frozen-system decisions and optional fraud labels."""

    validated: pd.DataFrame
    decisions: pd.DataFrame
    labels: pd.Series | None


def parse_label_series(series: pd.Series) -> pd.Series:
    """Parse an optional ``is_fraud`` column into booleans with clear errors."""
    parsed: list[bool] = []
    for position, value in enumerate(series):
        if isinstance(value, (bool, np.bool_)):
            parsed.append(bool(value))
            continue
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            raise predict.PredictionInputError(
                f"Column '{OPTIONAL_LABEL_COLUMN}' row {position + 1} is missing; "
                "expected True/False."
            )
        if isinstance(value, (int, float, np.integer, np.floating)):
            if value == 1:
                parsed.append(True)
                continue
            if value == 0:
                parsed.append(False)
                continue
        text = str(value).strip().lower()
        if text in predict.TRUE_TEXT_VALUES:
            parsed.append(True)
        elif text in predict.FALSE_TEXT_VALUES:
            parsed.append(False)
        else:
            raise predict.PredictionInputError(
                f"Column '{OPTIONAL_LABEL_COLUMN}' row {position + 1} must be "
                f"True/False; found {value!r}."
            )
    return pd.Series(parsed, index=series.index, dtype=bool)


def extract_optional_labels(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Remove label columns from an upload and return optional is_fraud labels.

    Label columns are never passed to the scoring function. They are kept only
    so that the dashboard can chart actual fraud when labels exist.
    """
    input_frame = frame.copy()
    labels: pd.Series | None = None
    if OPTIONAL_LABEL_COLUMN in input_frame.columns:
        labels = parse_label_series(input_frame[OPTIONAL_LABEL_COLUMN])
    for column in config.LABEL_COLUMNS:
        if column in input_frame.columns:
            input_frame = input_frame.drop(columns=[column])
    if labels is not None:
        labels = labels.reset_index(drop=True)
    return input_frame, labels


def score_uploaded_frame(
    frame: pd.DataFrame,
    model: Any,
    thresholds: dict[str, Any],
    history_snapshot: pd.DataFrame,
) -> ScoredTransactions:
    """Score a DataFrame through the same validation and scoring path as ``predict``."""
    input_frame, labels = extract_optional_labels(frame)
    validated = predict.validate_prediction_frame(input_frame)
    decisions = predict.score_transactions(
        validated, model, thresholds, history_snapshot
    )
    return ScoredTransactions(
        validated=validated, decisions=decisions, labels=labels
    )


def build_single_transaction_frame(values: dict[str, Any]) -> pd.DataFrame:
    """Build a one-row raw transaction frame in the shared input column order."""
    return pd.DataFrame([values], columns=predict.PREDICTION_INPUT_COLUMNS)


def read_uploaded_csv(data: bytes) -> pd.DataFrame:
    """Read uploaded CSV bytes with identifiers and categories as strings."""
    if not data or not data.strip():
        raise predict.PredictionInputError("The uploaded CSV file is empty.")
    string_columns = {
        column: str
        for column in (
            predict.IDENTIFIER_INPUT_COLUMNS + predict.CATEGORICAL_INPUT_COLUMNS
        )
    }
    try:
        return pd.read_csv(io.BytesIO(data), dtype=string_columns)
    except pd.errors.EmptyDataError as exc:
        raise predict.PredictionInputError(
            "The uploaded CSV file is empty."
        ) from exc
    except pd.errors.ParserError as exc:
        raise predict.PredictionInputError(
            f"The uploaded CSV could not be parsed: {exc}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise predict.PredictionInputError(
            "The uploaded file is not a UTF-8 text CSV."
        ) from exc


def build_decision_table(scored: ScoredTransactions) -> pd.DataFrame:
    """Combine key transaction fields, decisions and reasons into one table."""
    table = pd.DataFrame(
        {
            "transaction_id": scored.validated["transaction_id"].to_numpy(),
            "timestamp": scored.validated["timestamp"].to_numpy(),
            "txn_type": scored.validated["txn_type"].to_numpy(),
            "amount": scored.validated["amount"].to_numpy(),
            "fraud_score": scored.decisions["fraud_score"].to_numpy(),
            "decision": scored.decisions["decision"].to_numpy(),
            "rules_fired": scored.decisions["rules_fired"].to_numpy(),
            "reason": scored.decisions["reason"].to_numpy(),
        }
    )
    if scored.labels is not None:
        table["actual_is_fraud"] = scored.labels.astype(bool).to_numpy()
    return table


def build_hour_chart_data(scored: ScoredTransactions) -> pd.DataFrame:
    """Count flagged transactions (and actual fraud) for each hour 0-23."""
    timestamps = pd.to_datetime(scored.validated["timestamp"])
    frame = pd.DataFrame(
        {
            "hour": timestamps.dt.hour.to_numpy(),
            "Flagged": scored.decisions["decision"]
            .ne(rules.APPROVE)
            .astype(int)
            .to_numpy(),
        }
    )
    if scored.labels is not None:
        frame["Actual fraud"] = scored.labels.astype(int).to_numpy()
    grouped = frame.groupby("hour").sum()
    return grouped.reindex(CHART_HOURS, fill_value=0).astype(int)


def build_category_chart_data(scored: ScoredTransactions) -> pd.DataFrame:
    """Count flagged transactions (and actual fraud) by transaction type."""
    frame = pd.DataFrame(
        {
            "txn_type": scored.validated["txn_type"].astype(str).to_numpy(),
            "Flagged": scored.decisions["decision"]
            .ne(rules.APPROVE)
            .astype(int)
            .to_numpy(),
        }
    )
    if scored.labels is not None:
        frame["Actual fraud"] = scored.labels.astype(int).to_numpy()
    grouped = frame.groupby("txn_type").sum()
    present = grouped.index.tolist()
    ordered = [name for name in config.TXN_TYPES if name in present]
    ordered.extend(sorted(name for name in present if name not in ordered))
    return grouped.loc[ordered].astype(int)


@st.cache_resource
def load_artifacts() -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Load and cache the frozen model, thresholds and history snapshot."""
    return predict.load_scoring_artifacts()


def render_upload_results(scored: ScoredTransactions) -> None:
    """Display summary metrics, the decision table and the two charts."""
    counts = scored.decisions["decision"].value_counts()
    rule_rows = int(scored.decisions["rules_fired"].ne("none").sum())
    has_labels = scored.labels is not None
    metric_columns = st.columns(6 if has_labels else 5)
    metric_columns[0].metric("Transactions", len(scored.decisions))
    metric_columns[1].metric(rules.APPROVE, int(counts.get(rules.APPROVE, 0)))
    metric_columns[2].metric(rules.REVIEW, int(counts.get(rules.REVIEW, 0)))
    metric_columns[3].metric(rules.BLOCK, int(counts.get(rules.BLOCK, 0)))
    metric_columns[4].metric("Rows with a rule", rule_rows)
    if scored.labels is not None:
        metric_columns[5].metric("Actual fraud rows", int(scored.labels.sum()))
        st.caption(
            "The upload had label columns; is_fraud is used only for the actual "
            "fraud comparison and was removed before scoring."
        )

    st.subheader("Scored transactions")
    st.dataframe(build_decision_table(scored), hide_index=True)

    st.caption("Flagged means the final decision is Review or Block.")
    st.subheader("Flagged transactions by hour")
    st.bar_chart(
        build_hour_chart_data(scored),
        x_label="Hour of day",
        y_label="Transactions",
    )
    st.subheader("Flagged transactions by category")
    st.bar_chart(
        build_category_chart_data(scored),
        x_label="Transaction type",
        y_label="Transactions",
    )


def render_single_transaction_tab(
    model: Any,
    thresholds: dict[str, Any],
    history_snapshot: pd.DataFrame,
) -> None:
    """Render the single-transaction form and show its decision, score and reason."""
    st.subheader("Enter one transaction")
    st.caption(
        "New customers or receivers start with cold-start history (zero prior "
        "counts, missing prior average imputed by the model pipeline)."
    )
    with st.form("single_transaction_form"):
        left, middle, right = st.columns(3)
        with left:
            transaction_id = st.text_input(
                "Transaction ID", value="TXN_DASH_0001"
            )
            timestamp = st.text_input(
                "Timestamp (YYYY-MM-DD HH:MM:SS)",
                value="2026-04-01 12:00:00",
            )
            customer_id = st.text_input("Customer ID", value="C9999")
            receiver_id = st.text_input("Receiver ID", value="M001")
            txn_type = st.selectbox("Transaction type", config.TXN_TYPES)
            channel = st.selectbox("Channel", config.CHANNELS)
        with middle:
            city = st.selectbox("City", config.CITIES)
            kyc_level = st.selectbox("KYC level", config.KYC_LEVELS)
            amount = st.number_input(
                "Amount (PKR)", min_value=1.0, value=1000.0, step=100.0
            )
            balance_before = st.number_input(
                "Balance before (PKR)", min_value=0.0, value=5000.0, step=100.0
            )
            device_id = st.text_input("Device ID", value="D9999")
            is_new_device = st.checkbox("New device", value=False)
            is_new_receiver = st.checkbox("New receiver", value=False)
        with right:
            failed_pin_attempts = st.number_input(
                "Failed PIN attempts", min_value=0, value=0, step=1
            )
            account_age_days = st.number_input(
                "Account age (days)", min_value=0, value=100, step=1
            )
        submitted = st.form_submit_button("Score transaction")

    if submitted:
        values = {
            "transaction_id": transaction_id,
            "timestamp": timestamp,
            "customer_id": customer_id,
            "receiver_id": receiver_id,
            "txn_type": txn_type,
            "channel": channel,
            "city": city,
            "kyc_level": kyc_level,
            "amount": amount,
            "balance_before": balance_before,
            "device_id": device_id,
            "is_new_device": is_new_device,
            "is_new_receiver": is_new_receiver,
            "failed_pin_attempts": failed_pin_attempts,
            "account_age_days": account_age_days,
        }
        try:
            frame = build_single_transaction_frame(values)
            scored = score_uploaded_frame(
                frame, model, thresholds, history_snapshot
            )
        except (predict.PredictionInputError, ValueError, FileNotFoundError) as exc:
            st.error(f"Could not score the transaction: {exc}")
        else:
            result = scored.decisions.iloc[0]
            decision_columns = st.columns(3)
            decision_columns[0].metric("Decision", str(result["decision"]))
            decision_columns[1].metric(
                "Fraud score", f"{float(result['fraud_score']):.6f}"
            )
            decision_columns[2].metric("Rules fired", str(result["rules_fired"]))
            st.write("**Reason**")
            st.info(str(result["reason"]))


def main() -> None:
    """Render the Streamlit fraud-detection dashboard."""
    st.set_page_config(page_title="Mobile Wallet Fraud Detection", layout="wide")
    st.title("Mobile Wallet Fraud Detection")
    st.caption(
        "DS-505 Data Mining project (Embeque, Roll No. 4601). Experiment A "
        "synthetic mobile-wallet data, frozen Random Forest and rules R01-R09. "
        "No real customer data is used."
    )
    try:
        model, thresholds, history_snapshot = load_artifacts()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Scoring artifacts could not be loaded: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Frozen decision system")
        st.write(
            f"Model: {config.FINAL_MODEL_NAME} "
            f"(class_weight={config.FINAL_CLASS_WEIGHT})"
        )
        st.write(f"Review threshold: {thresholds['t_review']:.2f}")
        st.write(f"Block threshold: {thresholds['t_block']:.2f}")
        st.write(f"History snapshot rows: {len(history_snapshot):,}")
        st.caption(
            "Both views call the same shared scoring function as src/predict.py."
        )

    upload_tab, single_tab = st.tabs(["Upload CSV", "Single transaction"])
    with upload_tab:
        st.subheader("Upload a CSV of transactions")
        st.caption(
            "The CSV needs the 15 raw transaction columns without labels. "
            "Optional is_fraud/fraud_pattern columns are allowed and are used "
            "only for the actual-fraud chart, never for scoring. Try "
            "data/sample/new_transactions.csv or "
            "data/sample/transactions_sample.csv."
        )
        uploaded = st.file_uploader("CSV file", type=["csv"], key="csv_upload")
        if uploaded is None:
            st.info(
                "Upload a CSV file to score its transactions and see flagged "
                "transactions by hour and category."
            )
        else:
            try:
                raw_frame = read_uploaded_csv(uploaded.getvalue())
                scored = score_uploaded_frame(
                    raw_frame, model, thresholds, history_snapshot
                )
            except (
                predict.PredictionInputError,
                ValueError,
                FileNotFoundError,
            ) as exc:
                st.error(f"Could not score the uploaded CSV: {exc}")
            else:
                render_upload_results(scored)

    with single_tab:
        render_single_transaction_tab(model, thresholds, history_snapshot)


if __name__ == "__main__":
    main()
