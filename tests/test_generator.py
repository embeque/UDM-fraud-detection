"""Tests for the Experiment A synthetic transaction generator."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config
from src.generator import RAW_COLUMNS, generate_transactions, write_transactions


@pytest.fixture(scope="session")
def generated() -> pd.DataFrame:
    """Generate the default Experiment A dataset once for all tests."""
    return generate_transactions(seed=config.SEED)


def _has_transfer_burst(
    frame: pd.DataFrame, window_seconds: int = 600, min_count: int = 5
) -> bool:
    """Return True if any customer has ``min_count`` transfers in a window."""
    ordered = frame.sort_values(["customer_id", "timestamp"])
    for _, group in ordered.groupby("customer_id", observed=True):
        seconds = (
            group["timestamp"]
            .astype("datetime64[s]")
            .astype("int64")
            .to_numpy()
        )
        left = 0
        for right in range(len(seconds)):
            while seconds[right] - seconds[left] > window_seconds:
                left += 1
            if right - left + 1 >= min_count:
                return True
    return False


def test_defaults_match_spec() -> None:
    """Config defaults match the Level 1 minimums and section 4 defaults."""
    assert config.SEED == 42
    assert config.N_TRANSACTIONS == 30_000
    assert config.N_CUSTOMERS == 500
    assert config.TARGET_FRAUD_RATE == 0.02
    assert config.SIMULATION_START_DATE == "2026-01-01"
    assert config.SIMULATION_DAYS == 90
    assert config.N_TRANSACTIONS >= 20_000
    assert config.N_CUSTOMERS >= 100


def test_dataset_size_customers_and_fraud_rate(generated: pd.DataFrame) -> None:
    """L1: size, customer count and fraud rate are within the rules."""
    assert len(generated) == config.N_TRANSACTIONS
    assert generated["customer_id"].nunique() == config.N_CUSTOMERS
    assert generated["transaction_id"].is_unique
    fraud_rate = generated["is_fraud"].mean()
    assert 0.01 <= fraud_rate <= 0.03
    assert abs(fraud_rate - config.TARGET_FRAUD_RATE) < 0.001


def test_columns_types_and_categories(generated: pd.DataFrame) -> None:
    """The raw schema, dtypes, category values and basic ranges are valid."""
    df = generated
    assert list(df.columns) == RAW_COLUMNS
    assert "balance_after" not in df.columns

    for column in ("transaction_id", "customer_id", "receiver_id", "device_id"):
        assert isinstance(df[column].dtype, pd.StringDtype)
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    for column in ("txn_type", "channel", "city", "kyc_level", "fraud_pattern"):
        assert isinstance(df[column].dtype, pd.CategoricalDtype)
    for column in ("is_new_device", "is_new_receiver", "is_fraud"):
        assert df[column].dtype == bool
    for column in (
        "amount",
        "balance_before",
        "failed_pin_attempts",
        "account_age_days",
    ):
        assert pd.api.types.is_integer_dtype(df[column])

    assert (df["amount"] > 0).all()
    assert (df["balance_before"] >= 0).all()
    assert (df["failed_pin_attempts"] >= 0).all()
    assert (df["account_age_days"] >= 0).all()

    start = pd.Timestamp(config.SIMULATION_START_DATE)
    end = start + pd.Timedelta(days=config.SIMULATION_DAYS)
    assert df["timestamp"].min() >= start
    assert df["timestamp"].max() < end

    assert list(df["txn_type"].cat.categories) == config.TXN_TYPES
    assert list(df["channel"].cat.categories) == config.CHANNELS
    assert list(df["city"].cat.categories) == config.CITIES
    assert list(df["kyc_level"].cat.categories) == config.KYC_LEVELS
    assert list(df["fraud_pattern"].cat.categories) == (
        config.FRAUD_PATTERNS + [config.LEGIT_PATTERN]
    )

    # At least 10 features of at least 4 types: numeric, categorical,
    # timestamp and boolean.
    feature_types = {
        "numeric": 4,
        "categorical": 4,
        "timestamp": 1,
        "boolean": 3,
    }
    assert sum(feature_types.values()) >= 10
    assert len(feature_types) >= 4


def test_fraud_patterns_metadata_and_balance(
    generated: pd.DataFrame,
) -> None:
    """All five fraud patterns are present and roughly evenly split."""
    df = generated
    fraud = df[df["is_fraud"]]
    assert set(fraud["fraud_pattern"].astype(str)) == set(
        config.FRAUD_PATTERNS
    )
    assert (df.loc[~df["is_fraud"], "fraud_pattern"] == config.LEGIT_PATTERN).all()
    assert df["fraud_pattern"].isna().sum() == 0

    fraud_total = int(df["is_fraud"].sum())
    assert fraud_total == 600
    counts = fraud["fraud_pattern"].value_counts()
    expected = fraud_total / len(config.FRAUD_PATTERNS)
    for pattern in config.FRAUD_PATTERNS:
        assert abs(int(counts[pattern]) - expected) <= expected * 0.10


def test_velocity_burst_pattern(generated: pd.DataFrame) -> None:
    """Velocity bursts are 5-10 transfers by one customer within 10 minutes."""
    velocity = generated[generated["fraud_pattern"] == "velocity_burst"]
    assert len(velocity) > 0
    assert (velocity["txn_type"] == "transfer").all()
    assert velocity["customer_id"].nunique() >= 2
    for _, group in velocity.groupby("customer_id", observed=True):
        assert 5 <= len(group) <= 10
        span = group["timestamp"].max() - group["timestamp"].min()
        assert span <= pd.Timedelta(minutes=10)
        assert _has_transfer_burst(group)


def test_new_device_takeover_pattern(generated: pd.DataFrame) -> None:
    """Takeover rows use a new device, new receiver and large balance share."""
    takeover = generated[
        generated["fraud_pattern"] == "new_device_takeover"
    ]
    assert len(takeover) > 0
    assert takeover["is_new_device"].all()
    assert takeover["is_new_receiver"].all()
    assert (takeover["txn_type"] == "transfer").all()
    assert (takeover["failed_pin_attempts"] >= 3).mean() >= 0.50
    ratio = takeover["amount"] / takeover["balance_before"]
    assert ratio.between(0.45, 0.95).all()


def test_night_large_transfer_pattern(generated: pd.DataFrame) -> None:
    """Night fraud is a transfer between midnight and 05:59, >= PKR 50,000."""
    night = generated[
        generated["fraud_pattern"] == "night_large_transfer"
    ]
    assert len(night) > 0
    assert night["timestamp"].dt.hour.between(0, 5).all()
    assert (night["txn_type"] == "transfer").all()
    assert (night["amount"] >= 50_000).all()


def test_mule_receiver_pattern(generated: pd.DataFrame) -> None:
    """Mule receivers get payments from at least 10 senders within 24 hours."""
    mule = generated[generated["fraud_pattern"] == "mule_receiver"]
    assert len(mule) > 0
    for _, group in mule.groupby("receiver_id", observed=True):
        assert len(group) >= 10
        assert group["customer_id"].nunique() >= 10
        assert (group["txn_type"] == "transfer").all()
        span = group["timestamp"].max() - group["timestamp"].min()
        assert span <= pd.Timedelta(hours=24)


def test_amount_spike_pattern(generated: pd.DataFrame) -> None:
    """Amount spikes are daytime, known-device, >3x the customer average."""
    spike = generated[generated["fraud_pattern"] == "amount_spike"]
    assert len(spike) > 0
    assert spike["txn_type"].isin(["transfer", "cash_out"]).all()
    assert (~spike["is_new_device"]).all()
    assert spike["timestamp"].dt.hour.between(6, 22).all()

    legit_mean = (
        generated[~generated["is_fraud"]]
        .groupby("customer_id", observed=True)["amount"]
        .mean()
    )
    ratio = (
        spike["amount"].to_numpy()
        / spike["customer_id"].map(legit_mean).to_numpy()
    )
    assert (ratio > 3.0).all()


def test_stealthy_fraud_and_suspicious_legit(generated: pd.DataFrame) -> None:
    """L2: at least 20% of fraud is stealthy and 3% of legit looks suspicious."""
    df = generated
    hour = df["timestamp"].dt.hour
    stealthy = (
        (~df["is_new_device"])
        & hour.between(6, 22)
        & (df["amount"] <= config.STEALTH_AMOUNT_LIMIT_PKR)
    )
    stealth_share = (stealthy & df["is_fraud"]).sum() / df["is_fraud"].sum()
    assert stealth_share >= 0.20

    legit = df[~df["is_fraud"]].copy()
    legit_hour = legit["timestamp"].dt.hour
    legit_mean = legit.groupby("customer_id", observed=True)[
        "amount"
    ].transform("mean")
    suspicious = (
        legit["is_new_device"]
        | (
            legit_hour.between(0, 5)
            & (legit["txn_type"] == "transfer")
            & (legit["amount"] >= 20_000)
        )
        | (legit["amount"] > 3 * legit_mean)
    )
    assert suspicious.mean() >= 0.03

    # Each of the five suspicious-legitimate stories is present.
    assert legit["is_new_device"].sum() >= 100
    emergency = (
        legit_hour.between(0, 5)
        & (legit["txn_type"] == "transfer")
        & (legit["amount"] >= 20_000)
    )
    assert emergency.sum() >= 50
    assert (legit["amount"] > 3 * legit_mean).sum() >= 100
    legit_transfers = legit[legit["txn_type"] == "transfer"].copy()
    salary_or_eid = (legit_transfers["timestamp"].dt.day <= 3) | (
        legit_transfers["timestamp"].dt.date.isin(
            [pd.Timestamp("2026-03-20").date(), pd.Timestamp("2026-03-21").date()]
        )
    )
    assert _has_transfer_burst(legit_transfers[salary_or_eid])
    popular = False
    for _, group in legit_transfers.groupby("receiver_id", observed=True):
        span = group["timestamp"].max() - group["timestamp"].min()
        if group["customer_id"].nunique() >= 10 and span <= pd.Timedelta(
            hours=24
        ):
            popular = True
            break
    assert popular


def test_missing_values_are_about_one_percent(
    generated: pd.DataFrame,
) -> None:
    """City and channel have about 1% missing values, independent of label."""
    df = generated
    for column in ("city", "channel"):
        rate = df[column].isna().mean()
        assert 0.005 < rate < 0.015
        fraud_rate = df.loc[df["is_fraud"], column].isna().mean()
        legit_rate = df.loc[~df["is_fraud"], column].isna().mean()
        assert abs(fraud_rate - legit_rate) < 0.01
    other_missing = df.drop(columns=["city", "channel"]).isna().sum().sum()
    assert other_missing == 0


def test_balances_are_internally_consistent(generated: pd.DataFrame) -> None:
    """Each balance_before follows from the previous transaction."""
    ordered = generated.sort_values(
        ["customer_id", "timestamp", "transaction_id"]
    ).reset_index(drop=True)
    assert (ordered["balance_before"] >= 0).all()
    for _, group in ordered.groupby("customer_id", sort=False, observed=True):
        before = group["balance_before"].to_numpy(dtype=np.int64)
        amounts = group["amount"].to_numpy(dtype=np.int64)
        is_cash_in = group["txn_type"].astype(str).to_numpy() == "cash_in"
        expected_next = before[:-1] + np.where(
            is_cash_in[:-1], amounts[:-1], -amounts[:-1]
        )
        np.testing.assert_array_equal(before[1:], expected_next)


def test_new_flags_follow_warm_up_history(generated: pd.DataFrame) -> None:
    """is_new_* flags mark first uses in causal order; warm-up avoids all-new."""
    df = generated
    first_rows = df.sort_values(["timestamp", "transaction_id"]).groupby(
        "customer_id", observed=True
    ).head(1)
    assert first_rows["is_new_device"].mean() < 0.25
    assert first_rows["is_new_receiver"].mean() < 0.25

    ordered = df.sort_values(
        ["customer_id", "timestamp", "transaction_id"]
    )
    for _, group in ordered.groupby("customer_id", observed=True):
        seen_devices: set[str] = set()
        seen_receivers: set[str] = set()
        for device, receiver, new_device, new_receiver in zip(
            group["device_id"],
            group["receiver_id"],
            group["is_new_device"],
            group["is_new_receiver"],
        ):
            # A first observed use may be False when the device/receiver was
            # already known from the hidden warm-up history. A repeated use
            # must never be marked new.
            if bool(new_device):
                assert device not in seen_devices
            if bool(new_receiver):
                assert receiver not in seen_receivers
            seen_devices.add(device)
            seen_receivers.add(receiver)


def test_no_raw_feature_nearly_separates_classes(
    generated: pd.DataFrame,
) -> None:
    """No raw feature alone has ROC-AUC above 0.95."""
    df = generated
    target = df["is_fraud"]
    numeric_columns = [
        "amount",
        "balance_before",
        "failed_pin_attempts",
        "account_age_days",
        "is_new_device",
        "is_new_receiver",
    ]
    for column in numeric_columns:
        auc = roc_auc_score(target, df[column])
        assert auc <= 0.95, f"{column} AUC {auc:.4f}"
    for column in ("txn_type", "channel", "kyc_level"):
        for value in df[column].dropna().astype(str).unique():
            auc = roc_auc_score(target, (df[column] == value).astype(int))
            assert auc <= 0.95, f"{column}={value} AUC {auc:.4f}"
    hour_auc = roc_auc_score(target, df["timestamp"].dt.hour)
    assert hour_auc <= 0.95


def test_reproducibility_and_sample_output(
    generated: pd.DataFrame, tmp_path
) -> None:
    """Same seed gives identical data and CSV bytes; a new seed differs."""
    second = generate_transactions(seed=config.SEED)
    pd.testing.assert_frame_equal(generated, second)

    full_one = tmp_path / "one.csv"
    full_two = tmp_path / "two.csv"
    write_transactions(generated, full_one)
    write_transactions(second, full_two)
    hash_one = hashlib.sha256(full_one.read_bytes()).hexdigest()
    hash_two = hashlib.sha256(full_two.read_bytes()).hexdigest()
    assert hash_one == hash_two

    sample_path = tmp_path / "sample.csv"
    write_transactions(generated, full_one, sample_path=sample_path)
    sample = pd.read_csv(sample_path)
    assert len(sample) == config.SAMPLE_SIZE
    assert list(sample.columns) == RAW_COLUMNS
    assert sample["timestamp"].is_monotonic_increasing

    other = generate_transactions(seed=config.SEED + 1)
    assert not generated.equals(other)
