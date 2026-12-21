"""Tests for each business rule R01-R09 (firing, non-firing and boundaries)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src import decision, rules


def base_row(**overrides: Any) -> dict[str, Any]:
    """Return a benign feature row that fires no rule by default."""
    row: dict[str, Any] = {
        "txn_type": "transfer",
        "txn_count_10min": 1,
        "is_new_device": False,
        "amount_to_cust_avg": 1.0,
        "is_night": False,
        "amount": 1_000.0,
        "is_new_receiver": False,
        "failed_pin_attempts": 0,
        "distinct_senders_to_receiver_24h": 1,
        "account_age_days": 100.0,
        "amount_to_balance": 0.1,
    }
    row.update(overrides)
    return row


def test_base_row_fires_no_rule() -> None:
    """The baseline benign row returns no hits and Approve."""
    hits = rules.evaluate_rules(base_row())
    assert hits == []
    assert rules.rules_action(hits) == rules.APPROVE
    assert rules.rules_fired_text(hits) == "none"


def test_r01_velocity_burst_fires_at_five_and_not_at_four() -> None:
    """R01 requires transfer and at least 5 transfers in 10 minutes."""
    boundary = base_row(txn_count_10min=5)
    hit = rules.rule_r01(boundary)
    assert hit is not None
    assert hit.rule_id == "R01"
    assert hit.action == rules.BLOCK
    assert "velocity burst" in hit.reason.lower()
    assert rules.rule_r01(base_row(txn_count_10min=4)) is None
    assert rules.rule_r01(base_row(txn_count_10min=5, txn_type="cash_out")) is None


def test_r02_new_device_large_amount_fires_above_three_times() -> None:
    """R02 requires new device and amount_to_cust_avg strictly above 3."""
    fired = base_row(is_new_device=True, amount_to_cust_avg=3.01)
    hit = rules.rule_r02(fired)
    assert hit is not None
    assert hit.rule_id == "R02"
    assert hit.action == rules.BLOCK
    assert rules.rule_r02(base_row(is_new_device=True, amount_to_cust_avg=3.0)) is None
    assert rules.rule_r02(base_row(is_new_device=False, amount_to_cust_avg=3.01)) is None
    nan_row = base_row(is_new_device=True, amount_to_cust_avg=float("nan"))
    assert rules.rule_r02(nan_row) is None


def test_r03_night_large_transfer_fires_at_50000_not_below() -> None:
    """R03 requires night, transfer and amount >= PKR 50,000."""
    fired = base_row(is_night=True, amount=50_000.0)
    hit = rules.rule_r03(fired)
    assert hit is not None
    assert hit.rule_id == "R03"
    assert hit.action == rules.REVIEW
    assert rules.rule_r03(base_row(is_night=True, amount=49_999.99)) is None
    assert rules.rule_r03(base_row(is_night=False, amount=50_000.0)) is None
    assert (
        rules.rule_r03(base_row(is_night=True, amount=50_000.0, txn_type="cash_out"))
        is None
    )


def test_r04_amount_above_three_times_average() -> None:
    """R04 requires amount_to_cust_avg strictly above 3."""
    hit = rules.rule_r04(base_row(amount_to_cust_avg=3.01))
    assert hit is not None
    assert hit.rule_id == "R04"
    assert hit.action == rules.REVIEW
    assert rules.rule_r04(base_row(amount_to_cust_avg=3.0)) is None
    assert rules.rule_r04(base_row(amount_to_cust_avg=float("nan"))) is None


def test_r05_new_device_and_new_receiver() -> None:
    """R05 fires only when both new-device and new-receiver flags are true."""
    hit = rules.rule_r05(base_row(is_new_device=True, is_new_receiver=True))
    assert hit is not None
    assert hit.rule_id == "R05"
    assert hit.action == rules.REVIEW
    assert rules.rule_r05(base_row(is_new_device=True, is_new_receiver=False)) is None
    assert rules.rule_r05(base_row(is_new_device=False, is_new_receiver=True)) is None


def test_r06_failed_pin_attempts_at_three() -> None:
    """R06 fires at three or more failed PIN attempts."""
    hit = rules.rule_r06(base_row(failed_pin_attempts=3))
    assert hit is not None
    assert hit.rule_id == "R06"
    assert hit.action == rules.REVIEW
    assert rules.rule_r06(base_row(failed_pin_attempts=2)) is None


def test_r07_distinct_senders_at_ten_for_transfer() -> None:
    """R07 requires transfer and >= 10 distinct senders in 24 hours."""
    fired = base_row(distinct_senders_to_receiver_24h=10)
    hit = rules.rule_r07(fired)
    assert hit is not None
    assert hit.rule_id == "R07"
    assert hit.action == rules.REVIEW
    assert rules.rule_r07(base_row(distinct_senders_to_receiver_24h=9)) is None
    assert (
        rules.rule_r07(
            base_row(
                distinct_senders_to_receiver_24h=10, txn_type="merchant_payment"
            )
        )
        is None
    )


def test_r08_new_account_large_amount_boundaries() -> None:
    """R08 requires account age < 7 days and amount >= PKR 20,000."""
    fired = base_row(account_age_days=6.9, amount=20_000.0)
    hit = rules.rule_r08(fired)
    assert hit is not None
    assert hit.rule_id == "R08"
    assert hit.action == rules.REVIEW
    assert rules.rule_r08(base_row(account_age_days=7.0, amount=20_000.0)) is None
    assert rules.rule_r08(base_row(account_age_days=6.9, amount=19_999.99)) is None
    assert rules.rule_r08(base_row(account_age_days=6.9, amount=20_000.0)) is not None


def test_r09_new_receiver_emptying_wallet_boundaries() -> None:
    """R09 fires for transfer/cash_out, new receiver, amount_to_balance >= 0.9."""
    fired = base_row(
        txn_type="transfer",
        is_new_receiver=True,
        amount_to_balance=0.9,
    )
    hit = rules.rule_r09(fired)
    assert hit is not None
    assert hit.rule_id == "R09"
    assert hit.action == rules.REVIEW
    assert (
        rules.rule_r09(
            base_row(
                txn_type="cash_out",
                is_new_receiver=True,
                amount_to_balance=0.95,
            )
        )
        is not None
    )
    assert (
        rules.rule_r09(
            base_row(txn_type="transfer", is_new_receiver=True, amount_to_balance=0.89)
        )
        is None
    )
    assert (
        rules.rule_r09(
            base_row(txn_type="cash_in", is_new_receiver=True, amount_to_balance=0.95)
        )
        is None
    )
    assert (
        rules.rule_r09(
            base_row(txn_type="transfer", is_new_receiver=False, amount_to_balance=0.95)
        )
        is None
    )


def test_evaluate_rules_preserves_order_and_does_not_mutate_input() -> None:
    """Multiple hits are ordered R01-R09 and the input dictionary is unchanged."""
    row = base_row(
        txn_count_10min=5,
        amount_to_cust_avg=4.0,
        failed_pin_attempts=3,
    )
    original = dict(row)
    hits = rules.evaluate_rules(row)
    assert [hit.rule_id for hit in hits] == ["R01", "R04", "R06"]
    assert rules.rules_action(hits) == rules.BLOCK
    assert rules.rules_fired_text(hits) == "R01,R04,R06"
    reasons = rules.rule_reasons_text(hits)
    for rule_id in ("R01", "R04", "R06"):
        assert rule_id in reasons
    assert row == original


def test_most_severe_action_precedence() -> None:
    """Block outranks Review, which outranks Approve."""
    assert rules.most_severe_action([rules.APPROVE, rules.REVIEW]) == rules.REVIEW
    assert (
        rules.most_severe_action([rules.REVIEW, rules.BLOCK, rules.APPROVE])
        == rules.BLOCK
    )
    assert rules.most_severe_action([]) == rules.APPROVE


def test_evaluate_rules_frame_derives_time_features_from_timestamp() -> None:
    """Rule evaluation computes is_night from timestamp when it is absent."""
    frame = pd.DataFrame(
        [
            base_row(timestamp=pd.Timestamp("2026-02-01 01:30:00"), amount=60_000.0),
            base_row(timestamp=pd.Timestamp("2026-02-01 13:30:00"), amount=60_000.0),
        ]
    ).drop(columns=["is_night"])
    hits, codes = decision.evaluate_rules_frame(frame)
    assert [[hit.rule_id for hit in row_hits] for row_hits in hits] == [["R03"], []]
    assert codes.tolist() == [1, 0]
    assert "is_night" not in frame.columns


def test_rule_thresholds_and_risks_are_documented_for_all_rules() -> None:
    """Every rule function has metadata with condition, action and risk."""
    assert len(rules.RULE_FUNCTIONS) == 9
    assert list(rules.RULE_DEFINITIONS) == [f"R{i:02d}" for i in range(1, 10)]
    for rule_id, definition in rules.RULE_DEFINITIONS.items():
        assert definition.rule_id == rule_id
        assert definition.condition
        assert definition.action in {rules.REVIEW, rules.BLOCK}
        assert definition.reason
        assert definition.false_positive_risk
