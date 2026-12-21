"""Pure business rules (R01-R09) for the mobile wallet scenario.

Each rule is a pure function of one feature row. It returns a ``RuleHit``
when the rule fires and ``None`` otherwise. Rules never read the fraud label
and never modify their input. The same functions are used by validation,
``predict.py`` and the dashboard.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src import config

APPROVE = "Approve"
REVIEW = "Review"
BLOCK = "Block"
DECISION_LABELS = (APPROVE, REVIEW, BLOCK)
DECISION_CODES = {APPROVE: 0, REVIEW: 1, BLOCK: 2}
CODE_LABELS = {0: APPROVE, 1: REVIEW, 2: BLOCK}

Row = Mapping[str, Any] | pd.Series


@dataclass(frozen=True)
class RuleDefinition:
    """Human-readable metadata for one business rule."""

    rule_id: str
    condition: str
    action: str
    reason: str
    false_positive_risk: str


@dataclass(frozen=True)
class RuleHit:
    """A fired rule with its action and plain-English reason."""

    rule_id: str
    action: str
    reason: str


RULE_DEFINITIONS: dict[str, RuleDefinition] = {
    "R01": RuleDefinition(
        rule_id="R01",
        condition="txn_type == transfer and txn_count_10min >= 5",
        action=BLOCK,
        reason="Five or more transfers in the last 10 minutes (velocity burst).",
        false_positive_risk="Eid or salary-day distributions to several family members.",
    ),
    "R02": RuleDefinition(
        rule_id="R02",
        condition="is_new_device and amount_to_cust_avg > 3",
        action=BLOCK,
        reason="New device making a payment more than three times the customer's usual amount.",
        false_positive_risk="Genuine new phone plus a large purchase such as rent or fees.",
    ),
    "R03": RuleDefinition(
        rule_id="R03",
        condition="is_night and txn_type == transfer and amount >= 50,000",
        action=REVIEW,
        reason="Night-time transfer of PKR 50,000 or more.",
        false_positive_risk="Family emergency transfer at night.",
    ),
    "R04": RuleDefinition(
        rule_id="R04",
        condition="amount_to_cust_avg > 3",
        action=REVIEW,
        reason="Amount is more than three times the customer's usual transaction.",
        false_positive_risk="Rent, fees or another large planned payment.",
    ),
    "R05": RuleDefinition(
        rule_id="R05",
        condition="is_new_device and is_new_receiver",
        action=REVIEW,
        reason="New device sending to a receiver this customer has never paid.",
        false_positive_risk="Genuine new phone and a new payee at the same time.",
    ),
    "R06": RuleDefinition(
        rule_id="R06",
        condition="failed_pin_attempts >= 3",
        action=REVIEW,
        reason="Three or more failed PIN attempts before this transaction.",
        false_positive_risk="Forgetful user retrying a PIN.",
    ),
    "R07": RuleDefinition(
        rule_id="R07",
        condition="txn_type == transfer and distinct_senders_to_receiver_24h >= 10",
        action=REVIEW,
        reason="Ten or more different senders paid this receiver in the last 24 hours.",
        false_positive_risk="Committee or charity collector receiving many small payments.",
    ),
    "R08": RuleDefinition(
        rule_id="R08",
        condition="account_age_days < 7 and amount >= 20,000",
        action=REVIEW,
        reason="Transfer of PKR 20,000 or more from an account younger than seven days.",
        false_positive_risk="Genuine new user making a large payment.",
    ),
    "R09": RuleDefinition(
        rule_id="R09",
        condition=(
            "txn_type in {transfer, cash_out} and is_new_receiver "
            "and amount_to_balance >= 0.9"
        ),
        action=REVIEW,
        reason="New receiver receiving 90% or more of the balance by transfer or cash-out.",
        false_positive_risk="User emptying the wallet to a genuine new receiver.",
    ),
}


def _number(row: Row, column: str) -> float:
    """Return a numeric row value as float; missing or non-numeric is NaN."""
    value = row[column]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return float("nan")
    try:
        if pd.isna(value):
            return float("nan")
    except (TypeError, ValueError):
        pass
    return float(value)


def _flag(row: Row, column: str) -> bool:
    """Return a boolean flag from a bool, 0/1 number or common text value."""
    value = row[column]
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _text(row: Row, column: str) -> str:
    """Return a string row value; missing becomes an empty string."""
    value = row[column]
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _hit(rule_id: str) -> RuleHit:
    """Build a hit from the shared rule definition."""
    definition = RULE_DEFINITIONS[rule_id]
    return RuleHit(
        rule_id=definition.rule_id,
        action=definition.action,
        reason=definition.reason,
    )


def rule_r01(row: Row) -> RuleHit | None:
    """Fire R01: transfer and five or more transfers in 10 minutes -> Block."""
    if (
        _text(row, "txn_type") == "transfer"
        and _number(row, "txn_count_10min")
        >= config.RULE_R01_MIN_TXN_COUNT_10MIN
    ):
        return _hit("R01")
    return None


def rule_r02(row: Row) -> RuleHit | None:
    """Fire R02: new device and amount > 3x customer average -> Block."""
    if _flag(row, "is_new_device") and _number(row, "amount_to_cust_avg") > (
        config.RULE_R02_AMOUNT_TO_CUST_AVG_MAX
    ):
        return _hit("R02")
    return None


def rule_r03(row: Row) -> RuleHit | None:
    """Fire R03: night transfer of at least PKR 50,000 -> Review."""
    if (
        _flag(row, "is_night")
        and _text(row, "txn_type") == "transfer"
        and _number(row, "amount") >= config.RULE_R03_NIGHT_AMOUNT_MIN_PKR
    ):
        return _hit("R03")
    return None


def rule_r04(row: Row) -> RuleHit | None:
    """Fire R04: amount > 3x customer average -> Review."""
    if _number(row, "amount_to_cust_avg") > config.RULE_R04_AMOUNT_TO_CUST_AVG_MAX:
        return _hit("R04")
    return None


def rule_r05(row: Row) -> RuleHit | None:
    """Fire R05: new device and new receiver -> Review."""
    if _flag(row, "is_new_device") and _flag(row, "is_new_receiver"):
        return _hit("R05")
    return None


def rule_r06(row: Row) -> RuleHit | None:
    """Fire R06: three or more failed PIN attempts -> Review."""
    if _number(row, "failed_pin_attempts") >= config.RULE_R06_FAILED_PIN_MIN:
        return _hit("R06")
    return None


def rule_r07(row: Row) -> RuleHit | None:
    """Fire R07: transfer with 10+ distinct senders in 24 hours -> Review."""
    if (
        _text(row, "txn_type") == "transfer"
        and _number(row, "distinct_senders_to_receiver_24h")
        >= config.RULE_R07_DISTINCT_SENDERS_MIN
    ):
        return _hit("R07")
    return None


def rule_r08(row: Row) -> RuleHit | None:
    """Fire R08: account younger than 7 days and amount >= PKR 20,000 -> Review."""
    if (
        _number(row, "account_age_days") < config.RULE_R08_ACCOUNT_AGE_DAYS_MAX
        and _number(row, "amount") >= config.RULE_R08_AMOUNT_MIN_PKR
    ):
        return _hit("R08")
    return None


def rule_r09(row: Row) -> RuleHit | None:
    """Fire R09: transfer/cash-out, new receiver, amount >= 90% balance -> Review."""
    if (
        _text(row, "txn_type") in {"transfer", "cash_out"}
        and _flag(row, "is_new_receiver")
        and _number(row, "amount_to_balance")
        >= config.RULE_R09_AMOUNT_TO_BALANCE_MIN
    ):
        return _hit("R09")
    return None


RULE_FUNCTIONS: tuple[Callable[[Row], RuleHit | None], ...] = (
    rule_r01,
    rule_r02,
    rule_r03,
    rule_r04,
    rule_r05,
    rule_r06,
    rule_r07,
    rule_r08,
    rule_r09,
)


def evaluate_rules(row: Row) -> list[RuleHit]:
    """Return every rule hit for one row, in rule ID order."""
    hits: list[RuleHit] = []
    for rule_function in RULE_FUNCTIONS:
        hit = rule_function(row)
        if hit is not None:
            hits.append(hit)
    return hits


def most_severe_action(actions: Sequence[str]) -> str:
    """Return the most severe action among Approve/Review/Block (default Approve)."""
    if not actions:
        return APPROVE
    return max(actions, key=lambda action: DECISION_CODES[action])


def rules_action(hits: Sequence[RuleHit]) -> str:
    """Return the most severe action from fired rule hits (Approve if none)."""
    return most_severe_action([hit.action for hit in hits])


def action_code(action: str) -> int:
    """Return the integer severity code for an action label."""
    if action not in DECISION_CODES:
        raise ValueError(f"Unknown decision action: {action}")
    return DECISION_CODES[action]


def codes_to_labels(codes: Sequence[int] | Any) -> list[str]:
    """Convert numeric severity codes 0/1/2 to Approve/Review/Block labels."""
    return [CODE_LABELS[int(code)] for code in codes]


def rules_fired_text(hits: Sequence[RuleHit]) -> str:
    """Return rule IDs separated by commas, or ``none`` when no rule fired."""
    if not hits:
        return "none"
    return ",".join(hit.rule_id for hit in hits)


def rule_reasons_text(hits: Sequence[RuleHit]) -> str:
    """Return each fired rule ID, plain-English reason and action."""
    return "; ".join(
        f"{hit.rule_id}: {hit.reason} [{hit.action}]" for hit in hits
    )
