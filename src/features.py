"""Shared feature engineering for Experiment A.

All engineered features live here so training, ``predict.py`` and the dashboard
use exactly the same logic. Time features can run as a custom scikit-learn
transformer inside the modelling pipeline. History features are computed on the
time-sorted data using only the current row and earlier rows; they never use
``is_fraud`` or ``fraud_pattern``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TIME_FEATURES = ["hour", "day_of_week", "is_weekend", "is_night"]
HISTORY_FEATURES = [
    "txn_count_10min",
    "txn_count_1h",
    "amount_sum_1h",
    "seconds_since_prev_txn",
    "cust_avg_amount_prior",
    "amount_to_cust_avg",
    "amount_to_balance",
    "distinct_senders_to_receiver_24h",
]
ENGINEERED_FEATURES = TIME_FEATURES + HISTORY_FEATURES

TIME_REQUIRED_COLUMNS = ["timestamp"]
HISTORY_REQUIRED_COLUMNS = [
    "timestamp",
    "customer_id",
    "receiver_id",
    "txn_type",
    "amount",
    "balance_before",
]

TEN_MINUTES_SECONDS = 10 * 60
ONE_HOUR_SECONDS = 60 * 60
ONE_DAY_SECONDS = 24 * 60 * 60
NS_PER_SECOND = 1_000_000_000
TEN_MINUTES_NS = TEN_MINUTES_SECONDS * NS_PER_SECOND
ONE_HOUR_NS = ONE_HOUR_SECONDS * NS_PER_SECOND
ONE_DAY_NS = ONE_DAY_SECONDS * NS_PER_SECOND
MIN_PRIOR_TXNS_FOR_AVG = 5
NIGHT_END_HOUR = 6


def _validate_columns(
    df: pd.DataFrame, required_columns: list[str]
) -> None:
    """Raise a clear error if any required input column is missing."""
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            "Missing required feature columns: " + ", ".join(missing)
        )


def _timestamps_to_ns(series: pd.Series) -> np.ndarray:
    """Convert a timestamp series to integer nanoseconds."""
    timestamps = pd.to_datetime(series)
    return (
        timestamps.astype("datetime64[ns]")
        .astype("int64")
        .to_numpy(dtype=np.int64)
    )


def compute_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute calendar and night-time features from the timestamp column.

    Returns a DataFrame with the four ``TIME_FEATURES`` aligned to ``df``.
    No fitting or historical state is needed.
    """
    _validate_columns(df, TIME_REQUIRED_COLUMNS)
    timestamps = pd.to_datetime(df["timestamp"])
    hour = timestamps.dt.hour.astype("int64")
    day_of_week = timestamps.dt.day_of_week.astype("int64")
    result = pd.DataFrame(
        {
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": day_of_week >= 5,
            "is_night": hour < NIGHT_END_HOUR,
        },
        index=df.index,
    )
    return result[TIME_FEATURES]


def compute_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the eight causal history features for every input row.

    The rows are ordered by timestamp (ties keep input order), features use
    only earlier rows plus the current row, and the returned DataFrame is
    aligned to the input index/order. The function never reads label columns.
    """
    _validate_columns(df, HISTORY_REQUIRED_COLUMNS)
    n_rows = len(df)
    if n_rows == 0:
        return pd.DataFrame(
            columns=HISTORY_FEATURES, index=df.index
        )

    timestamps = pd.to_datetime(df["timestamp"])
    amounts = pd.to_numeric(df["amount"]).to_numpy(dtype=float)
    balances = pd.to_numeric(df["balance_before"]).to_numpy(dtype=float)

    work = pd.DataFrame(
        {
            "_pos": np.arange(n_rows, dtype=np.int64),
            "_time_ns": _timestamps_to_ns(timestamps),
            "_customer": df["customer_id"].to_numpy(),
            "_receiver": df["receiver_id"].to_numpy(),
            "_is_transfer": (
                df["txn_type"].astype(str).to_numpy() == "transfer"
            ),
            "_amount": amounts,
        }
    )
    work = work.sort_values(
        ["_time_ns", "_pos"], kind="mergesort"
    ).reset_index(drop=True)

    txn_count_10min = np.zeros(n_rows, dtype=np.int64)
    txn_count_1h = np.zeros(n_rows, dtype=np.int64)
    amount_sum_1h = np.zeros(n_rows, dtype=float)
    seconds_since_prev = np.full(n_rows, np.nan, dtype=float)
    cust_avg_prior = np.full(n_rows, np.nan, dtype=float)

    # Per-customer features: trailing transfer counts/sums, previous time and
    # average of earlier amounts (any transaction type).
    for _, group in work.groupby("_customer", sort=False, observed=True):
        positions = group["_pos"].to_numpy(dtype=np.int64)
        times = group["_time_ns"].to_numpy(dtype=np.int64)
        group_amounts = group["_amount"].to_numpy(dtype=float)
        is_transfer = group["_is_transfer"].to_numpy(dtype=bool)

        transfer_times: list[int] = []
        prefix_amount = [0.0]
        left_10min = 0
        left_1h = 0
        previous_time: int | None = None
        prior_sum = 0.0
        prior_count = 0

        for index in range(len(times)):
            time_ns = int(times[index])
            position = int(positions[index])
            if is_transfer[index]:
                transfer_times.append(time_ns)
                prefix_amount.append(
                    prefix_amount[-1] + float(group_amounts[index])
                )
            while (
                left_10min < len(transfer_times)
                and transfer_times[left_10min] < time_ns - TEN_MINUTES_NS
            ):
                left_10min += 1
            while (
                left_1h < len(transfer_times)
                and transfer_times[left_1h] < time_ns - ONE_HOUR_NS
            ):
                left_1h += 1

            txn_count_10min[position] = len(transfer_times) - left_10min
            txn_count_1h[position] = len(transfer_times) - left_1h
            amount_sum_1h[position] = (
                prefix_amount[-1] - prefix_amount[left_1h]
            )

            if previous_time is not None:
                seconds_since_prev[position] = (
                    time_ns - previous_time
                ) / NS_PER_SECOND
            previous_time = time_ns

            if prior_count >= MIN_PRIOR_TXNS_FOR_AVG:
                cust_avg_prior[position] = prior_sum / prior_count
            prior_sum += float(group_amounts[index])
            prior_count += 1

    # Distinct senders to each receiver in the inclusive trailing 24 hours.
    distinct_senders = np.zeros(n_rows, dtype=np.int64)
    for _, group in work.groupby("_receiver", sort=False, observed=True):
        positions = group["_pos"].to_numpy(dtype=np.int64)
        times = group["_time_ns"].to_numpy(dtype=np.int64)
        customers = group["_customer"].to_numpy()
        counts: dict[Any, int] = {}
        left = 0
        for right in range(len(times)):
            customer = customers[right]
            counts[customer] = counts.get(customer, 0) + 1
            while times[right] - times[left] > ONE_DAY_NS:
                old_customer = customers[left]
                counts[old_customer] -= 1
                if counts[old_customer] == 0:
                    del counts[old_customer]
                left += 1
            distinct_senders[int(positions[right])] = len(counts)

    amount_to_cust_avg = np.full(n_rows, np.nan, dtype=float)
    valid_avg = ~np.isnan(cust_avg_prior)
    amount_to_cust_avg[valid_avg] = (
        amounts[valid_avg] / cust_avg_prior[valid_avg]
    )
    amount_to_balance = np.full(n_rows, np.nan, dtype=float)
    valid_balance = balances > 0
    amount_to_balance[valid_balance] = (
        amounts[valid_balance] / balances[valid_balance]
    )

    result = pd.DataFrame(
        {
            "txn_count_10min": txn_count_10min,
            "txn_count_1h": txn_count_1h,
            "amount_sum_1h": amount_sum_1h,
            "seconds_since_prev_txn": seconds_since_prev,
            "cust_avg_amount_prior": cust_avg_prior,
            "amount_to_cust_avg": amount_to_cust_avg,
            "amount_to_balance": amount_to_balance,
            "distinct_senders_to_receiver_24h": distinct_senders,
        },
        index=df.index,
    )
    return result[HISTORY_FEATURES]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the four time feature columns added."""
    result = df.copy()
    time_features = compute_time_features(df)
    for column in TIME_FEATURES:
        result[column] = time_features[column]
    return result


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the eight history feature columns added."""
    result = df.copy()
    history_features = compute_history_features(df)
    for column in HISTORY_FEATURES:
        result[column] = history_features[column]
    return result


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the 12 engineered features, aligned to the input rows."""
    time_features = compute_time_features(df)
    history_features = compute_history_features(df)
    return pd.concat([time_features, history_features], axis=1)[
        ENGINEERED_FEATURES
    ]


class TimeFeatureTransformer(BaseEstimator, TransformerMixin):
    """Custom transformer extracting the four time features inside a pipeline.

    The transformer is stateless: it only reads the ``timestamp`` column and
    never uses the target label.
    """

    def fit(
        self, X: pd.DataFrame, y: Any = None
    ) -> TimeFeatureTransformer:
        """Return self; no parameters need fitting."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform a timestamp column into numeric time features.

        Values are cast to float so the transformer contributes numeric
        columns inside a scikit-learn model matrix.
        """
        return compute_time_features(X).astype(float)

    def get_feature_names_out(
        self, input_features: Any = None
    ) -> np.ndarray:
        """Return the output time feature names in order."""
        return np.asarray(TIME_FEATURES, dtype=object)
