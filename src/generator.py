"""Seeded synthetic transaction generator for Experiment A.

The generator builds a mobile-wallet transaction dataset with five fraud
patterns, realistic suspicious legitimate activity, causal warm-up history for
devices and receivers, consistent balances and about 1% missing city/channel.
A single ``numpy.random.Generator`` is created from the seed and passed
explicitly to every helper so the same seed always produces the same file.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config

START_DATE = pd.Timestamp(config.SIMULATION_START_DATE)

# Customer and amount profiles.
BASE_AMOUNT_MEDIAN = 2_000.0
BASE_AMOUNT_SIGMA = 0.55
MIN_BASE_AMOUNT = 300.0
MAX_BASE_AMOUNT = 25_000.0
BALANCE_MEDIAN = 30_000.0
BALANCE_SIGMA = 0.8
MIN_INITIAL_BALANCE = 2_000
MAX_INITIAL_BALANCE = 500_000
BALANCE_BUFFER = 5_000
END_BALANCE_RESERVE_MEDIAN = 25_000.0
END_BALANCE_RESERVE_SIGMA = 0.7
MIN_END_RESERVE = 3_000
MAX_END_RESERVE = 120_000
MIN_AMOUNT = 100
MOBILE_TOPUP_MAX = 5_000

# Warm-up and time distributions.
SECONDARY_DEVICE_PROB = 0.30
NEW_ACCOUNT_PROB = 0.08
VERIFIED_KYC_PROB = 0.80
MISSING_RATE = 0.01

TXN_TYPE_PROBS = np.array([0.30, 0.18, 0.15, 0.15, 0.17, 0.05])
TXN_AMOUNT_MULTIPLIER = {
    "transfer": 1.2,
    "cash_out": 1.3,
    "cash_in": 1.5,
    "bill_payment": 0.9,
    "merchant_payment": 0.8,
    "mobile_topup": 0.12,
}
CHANNEL_PROBS = {
    "transfer": np.array([0.75, 0.20, 0.05]),
    "cash_out": np.array([0.20, 0.10, 0.70]),
    "cash_in": np.array([0.10, 0.05, 0.85]),
    "bill_payment": np.array([0.85, 0.10, 0.05]),
    "merchant_payment": np.array([0.90, 0.05, 0.05]),
    "mobile_topup": np.array([0.70, 0.25, 0.05]),
}
CITY_WEIGHTS = np.array(
    [0.14, 0.16, 0.07, 0.06, 0.08, 0.07, 0.07, 0.05, 0.06, 0.06, 0.05, 0.13]
)
HOUR_WEIGHTS = np.array(
    [
        0.35,
        0.25,
        0.20,
        0.20,
        0.25,
        0.45,
        1.40,
        2.40,
        3.00,
        3.10,
        3.10,
        3.00,
        3.30,
        3.00,
        3.00,
        3.00,
        3.10,
        3.50,
        4.00,
        4.00,
        3.60,
        3.00,
        2.20,
        1.30,
    ]
)
FAILED_PIN_VALUES = np.array([0, 1, 2, 3, 4, 5])
FAILED_PIN_PROBS = np.array([0.900, 0.060, 0.025, 0.010, 0.003, 0.002])
SALARY_DAY_LIMIT = 3
SALARY_DAY_WEIGHT = 1.8
WEEKEND_WEIGHT = 1.1
EID_DATES_2026 = ("2026-03-20", "2026-03-21")
EID_WEIGHT = 2.0

# Receiver pools by type (receiver IDs are synthetic wallet/agent/biller IDs).
PEER_RECEIVERS = tuple(f"W{i:04d}" for i in range(1, 61))
AGENT_RECEIVERS = tuple(f"A{i:03d}" for i in range(1, 21))
BILLER_RECEIVERS = tuple(f"B{i:03d}" for i in range(1, 31))
MERCHANT_RECEIVERS = tuple(f"M{i:03d}" for i in range(1, 41))
TELCO_RECEIVERS = tuple(f"T{i:03d}" for i in range(1, 7))
RECEIVER_POOLS = {
    "peer": PEER_RECEIVERS,
    "agent": AGENT_RECEIVERS,
    "biller": BILLER_RECEIVERS,
    "merchant": MERCHANT_RECEIVERS,
    "telco": TELCO_RECEIVERS,
}
RECEIVER_CATEGORY = {
    "transfer": "peer",
    "cash_out": "agent",
    "cash_in": "agent",
    "bill_payment": "biller",
    "merchant_payment": "merchant",
    "mobile_topup": "telco",
}
WARM_RECEIVER_COUNTS = {
    "peer": (2, 4),
    "agent": (1, 2),
    "biller": (2, 3),
    "merchant": (2, 3),
    "telco": (1, 1),
}

# Suspicious legitimate activity counts (total == 1,326 rows at defaults).
N_NEW_PHONE_ROWS = 500
N_EMERGENCY_NIGHT_ROWS = 300
N_LARGE_PAYMENT_ROWS = 400
N_SALARY_BURSTS = 12
N_COMMITTEE_RECEIVERS = 3
N_COMMITTEE_SENDERS = 14
SALARY_BURST_ROWS = (5, 7)
SALARY_BURST_MAX_OFFSET_SECONDS = 540
COMMITTEE_SPAN_SECONDS = 6 * 3600
EMERGENCY_MIN_AMOUNT = 20_000
EMERGENCY_LARGE_AMOUNT = (50_000, 90_000)
LARGE_PAYMENT_MULTIPLIER = (4.0, 7.0)
LARGE_PAYMENT_TYPES = ("bill_payment", "merchant_payment", "transfer")
LARGE_PAYMENT_PROBS = np.array([0.40, 0.30, 0.30])

# Fraud-pattern parameters.
VELOCITY_SIZE_RANGE = (5, 10)
VELOCITY_MAX_OFFSET_SECONDS = 540
MULE_SIZE_RANGE = (10, 18)
MULE_MAX_OFFSET_SECONDS = 10 * 3600
TAKEOVER_PIN_PROB = 0.70
TAKEOVER_BALANCE_FRACTION = (0.50, 0.90)
NIGHT_LARGE_MIN_AMOUNT = 50_000
NIGHT_LARGE_MAX_AMOUNT = 120_000
NIGHT_LARGE_MULTIPLIER = (4.0, 7.0)
AMOUNT_SPIKE_MULTIPLIER = (5.0, 8.0)
AMOUNT_SPIKE_MIN_MULTIPLIER = 3.2
STEALTH_VELOCITY_AMOUNT = (500, 3_500)
MULE_AMOUNT = (800, 3_500)
MULE_START_HOUR = (7, 10)  # inclusive hours, so all rows end before 22:00

RAW_COLUMNS = [
    "transaction_id",
    "timestamp",
    "customer_id",
    "receiver_id",
    "txn_type",
    "channel",
    "city",
    "kyc_level",
    "amount",
    "balance_before",
    "device_id",
    "is_new_device",
    "is_new_receiver",
    "failed_pin_attempts",
    "account_age_days",
    "is_fraud",
    "fraud_pattern",
]


def _choice_from(rng: np.random.Generator, items: list[str] | tuple[str, ...]) -> str:
    """Return one item from a non-empty sequence using ``rng``."""
    return str(items[int(rng.integers(0, len(items)))])


def _hour_weights() -> np.ndarray:
    """Return normalised hour-of-day sampling probabilities."""
    return HOUR_WEIGHTS / HOUR_WEIGHTS.sum()


def _day_weights(start: pd.Timestamp, days: int) -> np.ndarray:
    """Return day sampling weights with salary-day, weekend and Eid boosts."""
    weights = np.ones(days, dtype=float)
    eid_offsets = {(pd.Timestamp(date) - start).days for date in EID_DATES_2026}
    for day_index in range(days):
        date = start + pd.Timedelta(days=day_index)
        if date.day <= SALARY_DAY_LIMIT:
            weights[day_index] *= SALARY_DAY_WEIGHT
        if date.weekday() >= 5:
            weights[day_index] *= WEEKEND_WEIGHT
        if day_index in eid_offsets:
            weights[day_index] *= EID_WEIGHT
    return weights / weights.sum()


def _salary_day_indices(start: pd.Timestamp, days: int) -> list[int]:
    """Return day indices that fall on the first days of a month."""
    return [
        index
        for index in range(days)
        if (start + pd.Timedelta(days=index)).day <= SALARY_DAY_LIMIT
    ]


def _random_timestamp(
    rng: np.random.Generator,
    start: pd.Timestamp,
    day_weights: np.ndarray,
    hour_weights: np.ndarray,
    hour_range: range | None = None,
) -> pd.Timestamp:
    """Sample one timestamp from the weighted day and hour distributions."""
    day_index = int(rng.choice(len(day_weights), p=day_weights))
    if hour_range is None:
        hour = int(rng.choice(24, p=hour_weights))
    else:
        hours = np.array(list(hour_range), dtype=int)
        probs = hour_weights[hours] / hour_weights[hours].sum()
        hour = int(rng.choice(hours, p=probs))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    return start + pd.Timedelta(
        days=day_index, hours=hour, minutes=minute, seconds=second
    )


def _sample_failed_pins(rng: np.random.Generator) -> int:
    """Sample failed PIN attempts for an ordinary legitimate transaction."""
    return int(rng.choice(FAILED_PIN_VALUES, p=FAILED_PIN_PROBS))


def _legit_amount(
    rng: np.random.Generator, customer: dict[str, Any], txn_type: str
) -> int:
    """Draw a skewed legitimate PKR amount for a customer and transaction type."""
    multiplier = TXN_AMOUNT_MULTIPLIER[txn_type]
    noise = float(rng.lognormal(0.0, 0.45))
    amount = customer["base_amount"] * multiplier * noise
    if txn_type == "mobile_topup":
        amount = float(np.clip(amount, MIN_AMOUNT, MOBILE_TOPUP_MAX))
    return max(MIN_AMOUNT, int(round(amount)))


def _choose_channel(rng: np.random.Generator, txn_type: str) -> str:
    """Sample a channel using the channel probabilities for the type."""
    return str(rng.choice(config.CHANNELS, p=CHANNEL_PROBS[txn_type]))


def _pick_receiver(
    rng: np.random.Generator,
    customer: dict[str, Any],
    txn_type: str,
    known_prob: float,
) -> str:
    """Pick a known or unseen receiver from the pool for this type."""
    category = RECEIVER_CATEGORY[txn_type]
    pool = RECEIVER_POOLS[category]
    known = customer["known_receivers"][category]
    if rng.random() < known_prob or not known:
        return _choice_from(rng, known if known else pool)
    unknown = [rid for rid in pool if rid not in customer["all_known_receivers"]]
    if not unknown:
        return _choice_from(rng, known if known else pool)
    return _choice_from(rng, unknown)


def _generate_customers(
    rng: np.random.Generator, n_customers: int, start: pd.Timestamp
) -> list[dict[str, Any]]:
    """Create customer profiles with warm-up devices and receivers."""
    city_probs = CITY_WEIGHTS / CITY_WEIGHTS.sum()
    profiles: list[dict[str, Any]] = []
    device_counter = 0
    for index in range(n_customers):
        customer_id = f"C{index + 1:04d}"
        city = str(rng.choice(config.CITIES, p=city_probs))
        kyc_level = (
            "verified" if rng.random() < VERIFIED_KYC_PROB else "basic"
        )
        base_amount = float(
            np.clip(
                rng.lognormal(np.log(BASE_AMOUNT_MEDIAN), BASE_AMOUNT_SIGMA),
                MIN_BASE_AMOUNT,
                MAX_BASE_AMOUNT,
            )
        )
        if rng.random() < NEW_ACCOUNT_PROB:
            open_days_ago = int(rng.integers(0, 7))
        else:
            open_days_ago = int(rng.integers(30, 2_000))
        account_open_date = start - pd.Timedelta(days=open_days_ago)

        device_counter += 1
        known_devices = [f"D{device_counter:05d}"]
        if rng.random() < SECONDARY_DEVICE_PROB:
            device_counter += 1
            known_devices.append(f"D{device_counter:05d}")

        known_receivers: dict[str, list[str]] = {}
        for category, (low, high) in WARM_RECEIVER_COUNTS.items():
            size = int(rng.integers(low, high + 1))
            picked = rng.choice(RECEIVER_POOLS[category], size=size, replace=False)
            known_receivers[category] = [str(item) for item in picked]
        all_known = set().union(*known_receivers.values())

        profiles.append(
            {
                "customer_id": customer_id,
                "city": city,
                "kyc_level": kyc_level,
                "base_amount": base_amount,
                "account_open_date": account_open_date,
                "known_devices": known_devices,
                "known_receivers": known_receivers,
                "all_known_receivers": all_known,
                "activity_weight": float(rng.lognormal(0.0, 0.5)),
            }
        )
    return profiles


def _add_event(
    events: list[dict[str, Any]],
    customer: dict[str, Any],
    timestamp: pd.Timestamp,
    txn_type: str,
    channel: str,
    device_id: str,
    receiver_id: str,
    amount: int | None,
    failed_pin_attempts: int,
    is_fraud: bool,
    fraud_pattern: str,
    scenario: str = "",
    balance_fraction: float | None = None,
) -> None:
    """Append one event dictionary to the event list."""
    events.append(
        {
            "customer_id": customer["customer_id"],
            "timestamp": timestamp,
            "txn_type": txn_type,
            "channel": channel,
            "city": customer["city"],
            "kyc_level": customer["kyc_level"],
            "amount": None if amount is None else int(amount),
            "device_id": device_id,
            "receiver_id": receiver_id,
            "failed_pin_attempts": int(failed_pin_attempts),
            "is_fraud": bool(is_fraud),
            "fraud_pattern": fraud_pattern,
            "scenario": scenario,
            "balance_fraction": balance_fraction,
            "event_seq": len(events),
        }
    )


def _generate_suspicious_legit_events(
    rng: np.random.Generator,
    events: list[dict[str, Any]],
    customers: list[dict[str, Any]],
    start: pd.Timestamp,
    day_weights: np.ndarray,
    hour_weights: np.ndarray,
    activity_probs: np.ndarray,
) -> None:
    """Add the five realistic suspicious-but-legitimate activity groups."""
    n_customers = len(customers)

    # 1. Genuine new phone: unseen device, sometimes a new payee.
    for index in range(N_NEW_PHONE_ROWS):
        customer = customers[int(rng.choice(n_customers, p=activity_probs))]
        timestamp = _random_timestamp(
            rng, start, day_weights, hour_weights
        )
        txn_type = str(rng.choice(config.TXN_TYPES, p=TXN_TYPE_PROBS))
        device_id = f"DN{index + 1:04d}"
        receiver_id = _pick_receiver(rng, customer, txn_type, known_prob=0.60)
        _add_event(
            events,
            customer,
            timestamp,
            txn_type,
            _choose_channel(rng, txn_type),
            device_id,
            receiver_id,
            _legit_amount(rng, customer, txn_type),
            _sample_failed_pins(rng),
            False,
            config.LEGIT_PATTERN,
            scenario="legit_new_phone",
        )

    # 2. Emergency night transfer, occasionally at or above PKR 50,000.
    for _ in range(N_EMERGENCY_NIGHT_ROWS):
        customer = customers[int(rng.choice(n_customers, p=activity_probs))]
        timestamp = _random_timestamp(
            rng, start, day_weights, hour_weights, hour_range=range(0, 6)
        )
        receiver_id = _pick_receiver(
            rng, customer, "transfer", known_prob=0.80
        )
        amount = max(
            EMERGENCY_MIN_AMOUNT,
            int(round(customer["base_amount"] * rng.uniform(2.0, 4.5))),
        )
        if rng.random() < 0.5:
            amount = max(
                amount,
                int(round(rng.uniform(*EMERGENCY_LARGE_AMOUNT))),
            )
        _add_event(
            events,
            customer,
            timestamp,
            "transfer",
            _choose_channel(rng, "transfer"),
            customer["known_devices"][0],
            receiver_id,
            amount,
            _sample_failed_pins(rng),
            False,
            config.LEGIT_PATTERN,
            scenario="legit_emergency_night",
        )

    # 3. Large rent or fee payment (above 3x the customer's typical spend).
    for _ in range(N_LARGE_PAYMENT_ROWS):
        customer = customers[int(rng.choice(n_customers, p=activity_probs))]
        timestamp = _random_timestamp(
            rng, start, day_weights, hour_weights
        )
        txn_type = str(
            rng.choice(LARGE_PAYMENT_TYPES, p=LARGE_PAYMENT_PROBS)
        )
        receiver_id = _pick_receiver(
            rng, customer, txn_type, known_prob=0.98
        )
        amount = max(
            MIN_AMOUNT,
            int(
                round(
                    customer["base_amount"]
                    * rng.uniform(*LARGE_PAYMENT_MULTIPLIER)
                )
            ),
        )
        _add_event(
            events,
            customer,
            timestamp,
            txn_type,
            _choose_channel(rng, txn_type),
            customer["known_devices"][0],
            receiver_id,
            amount,
            _sample_failed_pins(rng),
            False,
            config.LEGIT_PATTERN,
            scenario="legit_large_payment",
        )

    # 4. Salary-day or Eid bursts of 5-7 transfers within 10 minutes.
    salary_days = _salary_day_indices(start, len(day_weights))
    eid_days = [
        (pd.Timestamp(date) - start).days
        for date in EID_DATES_2026
        if 0 <= (pd.Timestamp(date) - start).days < len(day_weights)
    ]
    burst_days = salary_days + eid_days
    burst_customers = rng.choice(
        n_customers, size=N_SALARY_BURSTS, replace=False
    )
    for customer_index in burst_customers:
        customer = customers[int(customer_index)]
        size = int(rng.integers(SALARY_BURST_ROWS[0], SALARY_BURST_ROWS[1] + 1))
        day_index = int(burst_days[int(rng.integers(0, len(burst_days)))])
        base_time = start + pd.Timedelta(
            days=day_index,
            hours=int(rng.integers(9, 19)),
            minutes=int(rng.integers(0, 60)),
            seconds=int(rng.integers(0, 60)),
        )
        offsets = sorted(
            int(value)
            for value in rng.choice(
                np.arange(0, SALARY_BURST_MAX_OFFSET_SECONDS + 1),
                size=size,
                replace=False,
            )
        )
        for offset in offsets:
            receiver_id = _pick_receiver(
                rng, customer, "transfer", known_prob=0.80
            )
            _add_event(
                events,
                customer,
                base_time + pd.Timedelta(seconds=offset),
                "transfer",
                _choose_channel(rng, "transfer"),
                customer["known_devices"][0],
                receiver_id,
                _legit_amount(rng, customer, "transfer"),
                _sample_failed_pins(rng),
                False,
                config.LEGIT_PATTERN,
                scenario="legit_salary_burst",
            )

    # 5. Popular committee collectors receiving from 14 senders.
    for index in range(N_COMMITTEE_RECEIVERS):
        receiver_id = f"W7{index + 1:03d}"
        day_index = salary_days[index % len(salary_days)]
        base_time = start + pd.Timedelta(
            days=day_index,
            hours=int(rng.integers(8, 13)),
            minutes=int(rng.integers(0, 60)),
            seconds=int(rng.integers(0, 60)),
        )
        senders = rng.choice(
            n_customers, size=N_COMMITTEE_SENDERS, replace=False
        )
        offsets = sorted(
            int(value)
            for value in rng.choice(
                np.arange(0, COMMITTEE_SPAN_SECONDS + 1),
                size=len(senders),
                replace=False,
            )
        )
        for sender_index, offset in zip(senders, offsets):
            customer = customers[int(sender_index)]
            _add_event(
                events,
                customer,
                base_time + pd.Timedelta(seconds=offset),
                "transfer",
                _choose_channel(rng, "transfer"),
                customer["known_devices"][0],
                receiver_id,
                int(rng.integers(1_000, 5_001)),
                _sample_failed_pins(rng),
                False,
                config.LEGIT_PATTERN,
                scenario="legit_committee",
            )


def _generate_ordinary_legit_events(
    rng: np.random.Generator,
    events: list[dict[str, Any]],
    customers: list[dict[str, Any]],
    start: pd.Timestamp,
    day_weights: np.ndarray,
    hour_weights: np.ndarray,
    activity_probs: np.ndarray,
    n_rows: int,
) -> None:
    """Add routine legitimate transactions for all customers."""
    n_customers = len(customers)
    for _ in range(n_rows):
        customer = customers[int(rng.choice(n_customers, p=activity_probs))]
        timestamp = _random_timestamp(
            rng, start, day_weights, hour_weights
        )
        txn_type = str(rng.choice(config.TXN_TYPES, p=TXN_TYPE_PROBS))
        device_id = _choice_from(rng, customer["known_devices"])
        receiver_id = _pick_receiver(rng, customer, txn_type, known_prob=0.98)
        _add_event(
            events,
            customer,
            timestamp,
            txn_type,
            _choose_channel(rng, txn_type),
            device_id,
            receiver_id,
            _legit_amount(rng, customer, txn_type),
            _sample_failed_pins(rng),
            False,
            config.LEGIT_PATTERN,
            scenario="ordinary",
        )


def _random_partition(
    rng: np.random.Generator, total: int, low: int, high: int
) -> list[int]:
    """Split ``total`` into random parts each between ``low`` and ``high``."""
    if total == 0:
        return []

    @lru_cache(maxsize=None)
    def can_make(remaining: int) -> bool:
        """Return True if ``remaining`` can be split into valid parts."""
        if remaining == 0:
            return True
        if remaining < low:
            return False
        for part in range(low, min(high, remaining) + 1):
            if can_make(remaining - part):
                return True
        return False

    if not can_make(total):
        raise ValueError(
            f"Cannot split {total} into parts between {low} and {high}"
        )
    sizes: list[int] = []
    remaining = total
    while remaining > 0:
        options = [
            part
            for part in range(low, min(high, remaining) + 1)
            if can_make(remaining - part)
        ]
        chosen = int(options[int(rng.integers(0, len(options)))])
        sizes.append(chosen)
        remaining -= chosen
    return sizes


def _generate_fraud_events(
    rng: np.random.Generator,
    events: list[dict[str, Any]],
    customers: list[dict[str, Any]],
    start: pd.Timestamp,
    day_weights: np.ndarray,
    hour_weights: np.ndarray,
    pattern_counts: dict[str, int],
) -> None:
    """Add all five fraud patterns with roughly even row counts."""
    n_customers = len(customers)

    # 1. Velocity burst: 5-10 transfers by one customer within 10 minutes.
    velocity_sizes = _random_partition(
        rng, pattern_counts["velocity_burst"], *VELOCITY_SIZE_RANGE
    )
    velocity_customers = rng.choice(
        n_customers, size=len(velocity_sizes), replace=False
    )
    for burst_index, size in enumerate(velocity_sizes):
        customer = customers[int(velocity_customers[burst_index])]
        stealth = burst_index % 2 == 0
        if stealth:
            day_index = int(rng.choice(len(day_weights), p=day_weights))
            start_time = start + pd.Timedelta(
                days=day_index,
                hours=int(rng.integers(7, 20)),
                minutes=int(rng.integers(0, 60)),
                seconds=int(rng.integers(0, 60)),
            )
        else:
            start_time = _random_timestamp(
                rng, start, day_weights, hour_weights
            )
        offsets = sorted(
            int(value)
            for value in rng.choice(
                np.arange(0, VELOCITY_MAX_OFFSET_SECONDS + 1),
                size=size,
                replace=False,
            )
        )
        device_id = customer["known_devices"][0]
        for offset in offsets:
            if stealth:
                amount = int(rng.integers(*STEALTH_VELOCITY_AMOUNT, endpoint=True))
            else:
                amount = max(
                    MIN_AMOUNT,
                    int(
                        round(
                            customer["base_amount"] * rng.uniform(0.8, 2.0)
                        )
                    ),
                )
            receiver_id = _pick_receiver(
                rng, customer, "transfer", known_prob=0.50
            )
            failed_pins = int(rng.choice([0, 1], p=[0.90, 0.10]))
            _add_event(
                events,
                customer,
                start_time + pd.Timedelta(seconds=offset),
                "transfer",
                _choose_channel(rng, "transfer"),
                device_id,
                receiver_id,
                amount,
                failed_pins,
                True,
                "velocity_burst",
            )

    # 2. Night large transfer: 00:00-05:59, large for the customer.
    night_count = pattern_counts["night_large_transfer"]
    night_customers = rng.choice(
        n_customers, size=night_count, replace=night_count > n_customers
    )
    for customer_index in night_customers:
        customer = customers[int(customer_index)]
        timestamp = _random_timestamp(
            rng, start, day_weights, hour_weights, hour_range=range(0, 6)
        )
        amount = max(
            int(
                round(
                    customer["base_amount"]
                    * rng.uniform(*NIGHT_LARGE_MULTIPLIER)
                )
            ),
            int(
                round(
                    rng.uniform(
                        NIGHT_LARGE_MIN_AMOUNT, NIGHT_LARGE_MAX_AMOUNT
                    )
                )
            ),
        )
        receiver_id = _pick_receiver(
            rng, customer, "transfer", known_prob=0.70
        )
        failed_pins = int(rng.choice([0, 1, 2], p=[0.85, 0.10, 0.05]))
        _add_event(
            events,
            customer,
            timestamp,
            "transfer",
            _choose_channel(rng, "transfer"),
            customer["known_devices"][0],
            receiver_id,
            amount,
            failed_pins,
            True,
            "night_large_transfer",
        )

    # 4. Mule receiver: many different senders pay one receiver within 24 hours.
    mule_sizes = _random_partition(
        rng, pattern_counts["mule_receiver"], *MULE_SIZE_RANGE
    )
    for episode_index, size in enumerate(mule_sizes):
        receiver_id = f"W8{episode_index + 1:03d}"
        day_index = int(rng.choice(len(day_weights), p=day_weights))
        base_time = start + pd.Timedelta(
            days=day_index,
            hours=int(
                rng.integers(MULE_START_HOUR[0], MULE_START_HOUR[1] + 1)
            ),
            minutes=int(rng.integers(0, 60)),
            seconds=int(rng.integers(0, 60)),
        )
        offsets = sorted(
            int(value)
            for value in rng.choice(
                np.arange(0, MULE_MAX_OFFSET_SECONDS + 1),
                size=size,
                replace=False,
            )
        )
        senders = rng.choice(n_customers, size=size, replace=False)
        for sender_index, offset in zip(senders, offsets):
            customer = customers[int(sender_index)]
            failed_pins = int(rng.choice([0, 1], p=[0.92, 0.08]))
            _add_event(
                events,
                customer,
                base_time + pd.Timedelta(seconds=offset),
                "transfer",
                _choose_channel(rng, "transfer"),
                customer["known_devices"][0],
                receiver_id,
                int(rng.integers(*MULE_AMOUNT, endpoint=True)),
                failed_pins,
                True,
                "mule_receiver",
            )

    # 5. Amount spike: transfer or cash-out above 3x the customer average.
    for _ in range(pattern_counts["amount_spike"]):
        customer = customers[int(rng.integers(0, n_customers))]
        timestamp = _random_timestamp(
            rng, start, day_weights, hour_weights, hour_range=range(6, 23)
        )
        txn_type = "transfer" if rng.random() < 0.75 else "cash_out"
        receiver_id = _pick_receiver(
            rng, customer, txn_type, known_prob=0.80
        )
        amount = max(
            1_000,
            int(
                round(
                    customer["base_amount"]
                    * rng.uniform(*AMOUNT_SPIKE_MULTIPLIER)
                )
            ),
        )
        failed_pins = int(rng.choice([0, 1], p=[0.92, 0.08]))
        _add_event(
            events,
            customer,
            timestamp,
            txn_type,
            _choose_channel(rng, txn_type),
            customer["known_devices"][0],
            receiver_id,
            amount,
            failed_pins,
            True,
            "amount_spike",
        )

    # 5. New-device takeover: unseen device and receiver, large share of balance.
    # Generated last so each takeover is the customer's last transaction; this
    # keeps the balance after the large theft non-negative without inflating
    # the customer's initial balance.
    takeover_count = pattern_counts["new_device_takeover"]
    end = start + pd.Timedelta(days=len(day_weights))
    last_times = {
        customer["customer_id"]: start for customer in customers
    }
    for event in events:
        customer_id = event["customer_id"]
        if event["timestamp"] > last_times[customer_id]:
            last_times[customer_id] = event["timestamp"]
    eligible = [
        customer["customer_id"]
        for customer in customers
        if last_times[customer["customer_id"]]
        < end - pd.Timedelta(seconds=5)
    ]
    if takeover_count <= len(eligible):
        chosen = rng.choice(len(eligible), size=takeover_count, replace=False)
        takeover_customers = [eligible[int(index)] for index in chosen]
    else:
        chosen = rng.choice(
            n_customers, size=takeover_count, replace=True
        )
        takeover_customers = [
            customers[int(index)]["customer_id"] for index in chosen
        ]
    profile_by_id = {
        customer["customer_id"]: customer for customer in customers
    }
    for index, customer_id in enumerate(takeover_customers):
        customer = profile_by_id[customer_id]
        lower = last_times[customer_id] + pd.Timedelta(seconds=1)
        upper = end - pd.Timedelta(seconds=1)
        if lower >= upper:
            timestamp = upper
        else:
            span = int((upper - lower).total_seconds())
            timestamp = lower + pd.Timedelta(
                seconds=int(rng.integers(0, span + 1))
            )
        last_times[customer_id] = timestamp
        device_id = f"DT{index + 1:04d}"
        receiver_id = f"W9{index + 1:03d}"
        if rng.random() < TAKEOVER_PIN_PROB:
            failed_pins = int(rng.integers(3, 6))
        else:
            failed_pins = int(rng.integers(0, 3))
        _add_event(
            events,
            customer,
            timestamp,
            "transfer",
            _choose_channel(rng, "transfer"),
            device_id,
            receiver_id,
            None,
            failed_pins,
            True,
            "new_device_takeover",
            balance_fraction=float(
                rng.uniform(*TAKEOVER_BALANCE_FRACTION)
            ),
        )


def _enforce_amount_spikes(events: list[dict[str, Any]]) -> None:
    """Guarantee each amount spike exceeds 3x the customer's average.

    Both the customer's average legitimate amount and the causal average of
    earlier transactions are checked with a small safety margin above 3x.
    """
    legit_sum: dict[str, int] = {}
    legit_count: dict[str, int] = {}
    for event in events:
        if not event["is_fraud"] and event["amount"] is not None:
            customer_id = event["customer_id"]
            legit_sum[customer_id] = legit_sum.get(customer_id, 0) + int(
                event["amount"]
            )
            legit_count[customer_id] = legit_count.get(customer_id, 0) + 1

    prior_sum: dict[str, int] = {}
    prior_count: dict[str, int] = {}
    ordered = sorted(
        events, key=lambda event: (event["timestamp"], event["event_seq"])
    )
    for event in ordered:
        if event["amount"] is None:
            continue
        customer_id = event["customer_id"]
        if event["fraud_pattern"] == "amount_spike":
            mean_legit = legit_sum[customer_id] / legit_count[customer_id]
            baseline = mean_legit
            if prior_count.get(customer_id, 0) > 0:
                prior_mean = prior_sum[customer_id] / prior_count[customer_id]
                baseline = max(baseline, prior_mean)
            minimum = int(round(AMOUNT_SPIKE_MIN_MULTIPLIER * baseline)) + 1
            event["amount"] = max(int(event["amount"]), minimum)
        amount = int(event["amount"])
        prior_sum[customer_id] = prior_sum.get(customer_id, 0) + amount
        prior_count[customer_id] = prior_count.get(customer_id, 0) + 1


def _simulate_balances(
    customer_events: list[dict[str, Any]], initial_balance: int
) -> tuple[list[tuple[dict[str, Any], int, int]], int]:
    """Simulate a customer's events and return balances and minimum balance.

    ``balance_fraction`` events get their amount from the current balance at
    that point in time; all other events use their pre-generated amount.
    """
    balance = initial_balance
    minimum_after = balance
    computed: list[tuple[dict[str, Any], int, int]] = []
    for event in customer_events:
        balance_before = balance
        if event["balance_fraction"] is not None:
            amount = max(
                MIN_AMOUNT,
                int(round(balance_before * event["balance_fraction"])),
            )
        else:
            amount = int(event["amount"])
        if event["txn_type"] == "cash_in":
            balance_after = balance_before + amount
        else:
            balance_after = balance_before - amount
        computed.append((event, balance_before, amount))
        balance = balance_after
        minimum_after = min(minimum_after, balance_after)
    return computed, minimum_after


def _assign_balances(
    rng: np.random.Generator,
    events: list[dict[str, Any]],
    customers: list[dict[str, Any]],
) -> None:
    """Assign takeover amounts and consistent non-negative balance_before."""
    events_by_customer: dict[str, list[dict[str, Any]]] = {
        customer["customer_id"]: [] for customer in customers
    }
    for event in events:
        events_by_customer[event["customer_id"]].append(event)

    for customer in customers:
        customer_events = events_by_customer[customer["customer_id"]]
        customer_events.sort(
            key=lambda event: (event["timestamp"], event["event_seq"])
        )
        initial_balance = int(
            round(
                np.clip(
                    rng.lognormal(
                        np.log(BALANCE_MEDIAN), BALANCE_SIGMA
                    ),
                    MIN_INITIAL_BALANCE,
                    MAX_INITIAL_BALANCE,
                )
            )
        )
        while True:
            computed, minimum_after = _simulate_balances(
                customer_events, initial_balance
            )
            if minimum_after >= 0:
                break
            initial_balance += -minimum_after + BALANCE_BUFFER
        # Keep a realistic end-of-history reserve so balances do not all end at
        # zero; adding a reserve only increases every later balance because
        # takeover amounts are a fraction strictly below 1 of the balance.
        reserve = int(
            round(
                np.clip(
                    rng.lognormal(
                        np.log(END_BALANCE_RESERVE_MEDIAN),
                        END_BALANCE_RESERVE_SIGMA,
                    ),
                    MIN_END_RESERVE,
                    MAX_END_RESERVE,
                )
            )
        )
        initial_balance += reserve
        computed, minimum_after = _simulate_balances(
            customer_events, initial_balance
        )
        if minimum_after < 0:
            raise RuntimeError("balance reserve unexpectedly made balance negative")
        for event, balance_before, amount in computed:
            event["amount"] = int(amount)
            event["balance_before"] = int(balance_before)


def generate_transactions(
    seed: int = config.SEED,
    n_transactions: int = config.N_TRANSACTIONS,
    n_customers: int = config.N_CUSTOMERS,
    fraud_rate: float = config.TARGET_FRAUD_RATE,
    start_date: str = config.SIMULATION_START_DATE,
    days: int = config.SIMULATION_DAYS,
) -> pd.DataFrame:
    """Generate the synthetic Experiment A transaction dataset.

    Parameters
    ----------
    seed:
        Seed for the single ``numpy.random.Generator``.
    n_transactions:
        Exact number of output transactions.
    n_customers:
        Number of synthetic customers.
    fraud_rate:
        Target fraction of fraud transactions.
    start_date:
        First day of the simulation window (inclusive).
    days:
        Length of the simulation window in days.

    Returns
    -------
    pandas.DataFrame
        Raw columns in the order defined in ``RAW_COLUMNS``.

    """
    if not 0.0 < fraud_rate < 1.0:
        raise ValueError("fraud_rate must be between 0 and 1")
    if n_customers < 1 or n_transactions < 1 or days < 1:
        raise ValueError("sizes and days must be positive")

    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start_date)
    day_weights = _day_weights(start, days)
    hour_weights = _hour_weights()

    customers = _generate_customers(rng, n_customers, start)
    activity = np.array(
        [customer["activity_weight"] for customer in customers], dtype=float
    )
    activity_probs = activity / activity.sum()

    fraud_total = int(round(n_transactions * fraud_rate))
    base_count, remainder = divmod(fraud_total, len(config.FRAUD_PATTERNS))
    pattern_counts = {
        pattern: base_count + (1 if index < remainder else 0)
        for index, pattern in enumerate(config.FRAUD_PATTERNS)
    }
    legit_total = n_transactions - fraud_total

    events: list[dict[str, Any]] = []
    _generate_suspicious_legit_events(
        rng,
        events,
        customers,
        start,
        day_weights,
        hour_weights,
        activity_probs,
    )
    suspicious_legit = len(events)
    if suspicious_legit > legit_total:
        raise ValueError("Not enough legitimate rows for suspicious episodes")
    _generate_ordinary_legit_events(
        rng,
        events,
        customers,
        start,
        day_weights,
        hour_weights,
        activity_probs,
        legit_total - suspicious_legit,
    )
    _generate_fraud_events(
        rng,
        events,
        customers,
        start,
        day_weights,
        hour_weights,
        pattern_counts,
    )
    _enforce_amount_spikes(events)

    _assign_balances(rng, events, customers)

    ordered = sorted(
        events, key=lambda event: (event["timestamp"], event["event_seq"])
    )
    known_devices = {
        customer["customer_id"]: set(customer["known_devices"])
        for customer in customers
    }
    known_receivers = {
        customer["customer_id"]: set(customer["all_known_receivers"])
        for customer in customers
    }
    is_new_device: list[bool] = []
    is_new_receiver: list[bool] = []
    for event in ordered:
        customer_id = event["customer_id"]
        new_device = event["device_id"] not in known_devices[customer_id]
        if new_device:
            known_devices[customer_id].add(event["device_id"])
        new_receiver = event["receiver_id"] not in known_receivers[customer_id]
        if new_receiver:
            known_receivers[customer_id].add(event["receiver_id"])
        is_new_device.append(new_device)
        is_new_receiver.append(new_receiver)

    open_dates = {
        customer["customer_id"]: customer["account_open_date"]
        for customer in customers
    }
    account_age_days = [
        int((event["timestamp"].normalize() - open_dates[event["customer_id"]]).days)
        for event in ordered
    ]

    df = pd.DataFrame(
        {
            "transaction_id": [
                f"TXN{index:06d}" for index in range(1, len(ordered) + 1)
            ],
            "timestamp": [event["timestamp"] for event in ordered],
            "customer_id": [event["customer_id"] for event in ordered],
            "receiver_id": [event["receiver_id"] for event in ordered],
            "txn_type": [event["txn_type"] for event in ordered],
            "channel": [event["channel"] for event in ordered],
            "city": [event["city"] for event in ordered],
            "kyc_level": [event["kyc_level"] for event in ordered],
            "amount": [event["amount"] for event in ordered],
            "balance_before": [event["balance_before"] for event in ordered],
            "device_id": [event["device_id"] for event in ordered],
            "is_new_device": is_new_device,
            "is_new_receiver": is_new_receiver,
            "failed_pin_attempts": [
                event["failed_pin_attempts"] for event in ordered
            ],
            "account_age_days": account_age_days,
            "is_fraud": [event["is_fraud"] for event in ordered],
            "fraud_pattern": [event["fraud_pattern"] for event in ordered],
        }
    )

    # Missing values are generated independently of the fraud label.
    city_missing = rng.random(len(df)) < MISSING_RATE
    channel_missing = rng.random(len(df)) < MISSING_RATE
    df["city"] = df["city"].astype(object)
    df["channel"] = df["channel"].astype(object)
    df.loc[city_missing, "city"] = np.nan
    df.loc[channel_missing, "channel"] = np.nan

    df["transaction_id"] = df["transaction_id"].astype("string")
    df["customer_id"] = df["customer_id"].astype("string")
    df["receiver_id"] = df["receiver_id"].astype("string")
    df["device_id"] = df["device_id"].astype("string")
    df["txn_type"] = pd.Categorical(df["txn_type"], categories=config.TXN_TYPES)
    df["channel"] = pd.Categorical(df["channel"], categories=config.CHANNELS)
    df["city"] = pd.Categorical(df["city"], categories=config.CITIES)
    df["kyc_level"] = pd.Categorical(
        df["kyc_level"], categories=config.KYC_LEVELS
    )
    df["fraud_pattern"] = pd.Categorical(
        df["fraud_pattern"],
        categories=config.FRAUD_PATTERNS + [config.LEGIT_PATTERN],
    )
    for column in ("is_new_device", "is_new_receiver", "is_fraud"):
        df[column] = df[column].astype(bool)
    for column in (
        "amount",
        "balance_before",
        "failed_pin_attempts",
        "account_age_days",
    ):
        df[column] = df[column].astype("int64")
    return df[RAW_COLUMNS]


def write_transactions(
    df: pd.DataFrame,
    output_path: Path,
    sample_path: Path | None = None,
    sample_size: int = config.SAMPLE_SIZE,
    seed: int = config.SEED,
) -> None:
    """Write the full dataset and an optional small chronological sample."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    if sample_path is not None:
        sample_path = Path(sample_path)
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        size = min(sample_size, len(df))
        sample = (
            df.sample(n=size, random_state=seed)
            .sort_values(["timestamp", "transaction_id"])
            .reset_index(drop=True)
        )
        sample.to_csv(sample_path, index=False, date_format="%Y-%m-%d %H:%M:%S")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the generator."""
    parser = argparse.ArgumentParser(
        description="Generate the synthetic mobile-wallet transaction dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.DATA_GENERATED_DIR / "transactions.csv",
        help="Path for the full generated CSV.",
    )
    parser.add_argument(
        "--sample-output",
        type=Path,
        default=config.DATA_SAMPLE_DIR / "transactions_sample.csv",
        help="Path for the small committed sample CSV ('' to skip).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=config.SAMPLE_SIZE,
        help="Number of rows in the sample CSV.",
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--n-transactions", type=int, default=config.N_TRANSACTIONS
    )
    parser.add_argument("--n-customers", type=int, default=config.N_CUSTOMERS)
    parser.add_argument(
        "--fraud-rate", type=float, default=config.TARGET_FRAUD_RATE
    )
    parser.add_argument(
        "--start-date", type=str, default=config.SIMULATION_START_DATE
    )
    parser.add_argument("--days", type=int, default=config.SIMULATION_DAYS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Generate the dataset and write the full CSV and sample CSV."""
    args = parse_args(argv)
    df = generate_transactions(
        seed=args.seed,
        n_transactions=args.n_transactions,
        n_customers=args.n_customers,
        fraud_rate=args.fraud_rate,
        start_date=args.start_date,
        days=args.days,
    )
    sample_path = args.sample_output if str(args.sample_output) else None
    write_transactions(
        df,
        args.output,
        sample_path=sample_path,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    fraud_count = int(df["is_fraud"].sum())
    print(
        f"Wrote {len(df):,} transactions "
        f"({fraud_count:,} fraud, {fraud_count / len(df):.2%}) to {args.output}"
    )
    if sample_path is not None:
        print(
            f"Wrote sample of {min(args.sample_size, len(df))} rows "
            f"to {sample_path}"
        )


if __name__ == "__main__":
    main()
