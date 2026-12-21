"""Tests for prediction input validation, shared scoring and the CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config, decision, evaluate, pipeline, predict, rules


def _raw_input_frame(generated: pd.DataFrame) -> pd.DataFrame:
    """Return prediction input columns without label columns."""
    return generated[predict.PREDICTION_INPUT_COLUMNS].copy()


def _cold_start_row() -> pd.DataFrame:
    """Return one valid new-customer transaction after the snapshot window."""
    return pd.DataFrame(
        [
            {
                "transaction_id": "TXN_NEW_0001",
                "timestamp": "2026-04-01 12:00:00",
                "customer_id": "C9999",
                "receiver_id": "W9999",
                "txn_type": "transfer",
                "channel": "app",
                "city": "Multan",
                "kyc_level": "basic",
                "amount": 1_000,
                "balance_before": 5_000,
                "device_id": "D9999",
                "is_new_device": False,
                "is_new_receiver": False,
                "failed_pin_attempts": 0,
                "account_age_days": 100,
            }
        ]
    )


def test_saved_history_snapshot_is_label_free_and_matches_generated(
    generated: pd.DataFrame,
) -> None:
    """The saved snapshot is label-free and equals the generated history columns."""
    snapshot = predict.load_history_snapshot()
    assert list(snapshot.columns) == pipeline.HISTORY_SNAPSHOT_COLUMNS
    assert set(config.LABEL_COLUMNS).isdisjoint(snapshot.columns)
    assert len(snapshot) == len(generated) == config.N_TRANSACTIONS
    assert snapshot["transaction_id"].is_unique
    expected = pipeline.build_history_snapshot(generated)
    assert snapshot["transaction_id"].tolist() == expected["transaction_id"].tolist()
    for column in ("timestamp", "customer_id", "receiver_id", "txn_type"):
        assert snapshot[column].astype(str).tolist() == expected[column].astype(str).tolist()
    for column in ("amount", "balance_before"):
        np.testing.assert_allclose(
            snapshot[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
        )
    with open(config.DECISION_THRESHOLDS_PATH, encoding="utf-8") as handle:
        frozen = json.load(handle)
    assert frozen["history_snapshot_artifact"] == "models/history_snapshot.csv"
    assert frozen["history_snapshot_columns"] == pipeline.HISTORY_SNAPSHOT_COLUMNS
    assert frozen["history_snapshot_rows"] == len(snapshot)


def test_build_history_snapshot_drops_labels_and_other_identifiers(
    generated: pd.DataFrame,
) -> None:
    """Snapshot building keeps only history columns, never labels or extra IDs."""
    snapshot = pipeline.build_history_snapshot(generated)
    assert list(snapshot.columns) == pipeline.HISTORY_SNAPSHOT_COLUMNS
    for column in config.LABEL_COLUMNS + ["device_id"]:
        assert column not in snapshot.columns
    flipped = generated.copy()
    flipped["is_fraud"] = ~flipped["is_fraud"]
    flipped["fraud_pattern"] = "changed"
    pd.testing.assert_frame_equal(snapshot, pipeline.build_history_snapshot(flipped))


def test_prediction_features_match_training_features_for_same_rows(
    generated: pd.DataFrame,
) -> None:
    """Features and scores from predict equal training features on the same rows."""
    frozen_model = joblib.load(config.FINAL_MODEL_PATH)
    snapshot = predict.load_history_snapshot()
    chosen_positions = sorted(
        set([0, 1, 14_999, 15_000, len(generated) - 1])
        | set(
            generated.sample(n=40, random_state=7).index.tolist()
        )
    )
    subset = generated.iloc[chosen_positions].sample(
        frac=1.0, random_state=11
    )
    input_frame = _raw_input_frame(subset)
    validated = predict.validate_prediction_frame(input_frame)
    prediction_features = predict.build_prediction_features(validated, snapshot)

    training_frame = pipeline.build_model_frame(generated)
    expected = training_frame[pipeline.MODEL_INPUT_COLUMNS].loc[subset.index]
    expected = expected.reset_index(drop=True)
    assert list(prediction_features.columns) == pipeline.MODEL_INPUT_COLUMNS
    for column in pipeline.MODEL_INPUT_COLUMNS:
        left = prediction_features[column].reset_index(drop=True)
        right = expected[column].reset_index(drop=True)
        if column == "timestamp":
            assert list(pd.to_datetime(left)) == list(pd.to_datetime(right))
        elif column in pipeline.CATEGORICAL_COLUMNS:
            left_values = [None if pd.isna(value) else str(value) for value in left]
            right_values = [None if pd.isna(value) else str(value) for value in right]
            assert left_values == right_values
        else:
            np.testing.assert_allclose(
                left.astype(float),
                right.astype(float),
                equal_nan=True,
                err_msg=f"Mismatch in feature {column}",
            )

    expected_scores = np.round(
        evaluate.positive_class_scores(frozen_model, expected),
        config.PREDICTION_SCORE_DECIMALS,
    )
    with open(config.DECISION_THRESHOLDS_PATH, encoding="utf-8") as handle:
        thresholds = json.load(handle)
    scored = predict.score_transactions(
        input_frame, frozen_model, thresholds, snapshot
    )
    assert scored["transaction_id"].tolist() == input_frame["transaction_id"].tolist()
    np.testing.assert_allclose(
        scored["fraud_score"].to_numpy(dtype=float), expected_scores
    )
    model_codes = decision.model_decision_codes(
        expected_scores,
        float(thresholds["t_review"]),
        float(thresholds["t_block"]),
    )
    _hits, rule_codes = decision.evaluate_rules_frame(expected)
    combined_codes = decision.combine_decision_codes(model_codes, rule_codes)
    assert scored["decision"].tolist() == rules.codes_to_labels(combined_codes)


def test_build_prediction_features_merges_history_and_replaces_own_snapshot_row(
    generated: pd.DataFrame,
) -> None:
    """New rows extend history and re-scored rows are not double counted."""
    snapshot = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "timestamp": pd.Timestamp("2026-01-01 10:00:00"),
                "customer_id": "C1",
                "receiver_id": "W1",
                "txn_type": "transfer",
                "amount": 1_000,
                "balance_before": 5_000,
            }
        ]
    )
    template = _raw_input_frame(generated).iloc[[0]].copy()
    new_row = template.copy()
    new_row["transaction_id"] = "T2"
    new_row["timestamp"] = "2026-01-01 10:05:00"
    new_row["customer_id"] = "C1"
    new_row["receiver_id"] = "W1"
    new_row["txn_type"] = "transfer"
    new_row["amount"] = 500
    new_row["balance_before"] = 4_000
    new_row["device_id"] = "D1"
    new_row["is_new_device"] = False
    new_row["is_new_receiver"] = False
    new_row["failed_pin_attempts"] = 0
    new_row["account_age_days"] = 20
    new_row["channel"] = "app"
    new_row["city"] = "Multan"
    new_row["kyc_level"] = "basic"

    validated_new = predict.validate_prediction_frame(new_row)
    features_new = predict.build_prediction_features(validated_new, snapshot)
    assert features_new["txn_count_10min"].iloc[0] == 2
    assert features_new["txn_count_1h"].iloc[0] == 2
    assert features_new["amount_sum_1h"].iloc[0] == 1_500
    assert features_new["seconds_since_prev_txn"].iloc[0] == 300
    assert features_new["distinct_senders_to_receiver_24h"].iloc[0] == 1

    re_score_row = template.copy()
    re_score_row["transaction_id"] = "T1"
    re_score_row["timestamp"] = "2026-01-01 10:00:00"
    re_score_row["customer_id"] = "C1"
    re_score_row["receiver_id"] = "W1"
    re_score_row["txn_type"] = "transfer"
    re_score_row["amount"] = 1_000
    re_score_row["balance_before"] = 5_000
    re_score_row["device_id"] = "D1"
    re_score_row["is_new_device"] = False
    re_score_row["is_new_receiver"] = False
    re_score_row["failed_pin_attempts"] = 0
    re_score_row["account_age_days"] = 20
    re_score_row["channel"] = "app"
    re_score_row["city"] = "Multan"
    re_score_row["kyc_level"] = "basic"
    validated_existing = predict.validate_prediction_frame(re_score_row)
    features_existing = predict.build_prediction_features(
        validated_existing, snapshot
    )
    assert features_existing["txn_count_10min"].iloc[0] == 1
    assert features_existing["txn_count_1h"].iloc[0] == 1
    assert features_existing["amount_sum_1h"].iloc[0] == 1_000
    assert np.isnan(features_existing["seconds_since_prev_txn"].iloc[0])


def test_cold_start_new_customer_and_receiver_features_and_reason() -> None:
    """Cold-start rows get zero history, missing prior average and a valid reason."""
    snapshot = predict.load_history_snapshot()
    frame = _cold_start_row()
    validated = predict.validate_prediction_frame(frame)
    features = predict.build_prediction_features(validated, snapshot)
    assert features["txn_count_10min"].iloc[0] == 1
    assert features["txn_count_1h"].iloc[0] == 1
    assert features["amount_sum_1h"].iloc[0] == 1_000
    assert np.isnan(features["seconds_since_prev_txn"].iloc[0])
    assert np.isnan(features["cust_avg_amount_prior"].iloc[0])
    assert np.isnan(features["amount_to_cust_avg"].iloc[0])
    assert features["amount_to_balance"].iloc[0] == pytest.approx(0.2)
    assert features["distinct_senders_to_receiver_24h"].iloc[0] == 1

    model, thresholds, loaded_snapshot = predict.load_scoring_artifacts()
    scored = predict.score_transactions(
        frame, model, thresholds, loaded_snapshot
    )
    assert len(scored) == 1
    row = scored.iloc[0]
    assert row["transaction_id"] == "TXN_NEW_0001"
    assert 0.0 <= float(row["fraud_score"]) <= 1.0
    assert row["decision"] in rules.DECISION_LABELS
    assert row["rules_fired"] == "none"
    assert "Model score" in row["reason"]
    assert "Rules fired: none" in row["reason"]
    assert f"Final decision: {row['decision']}" in row["reason"]


def test_build_decision_reason_covers_approve_block_and_escalation() -> None:
    """Reasons include score against thresholds, every rule hit and escalation."""
    approve_reason = predict.build_decision_reason(
        score=0.01,
        model_action=rules.APPROVE,
        final_action=rules.APPROVE,
        hits=[],
        t_review=0.09,
        t_block=0.64,
    )
    assert "Model score 0.010000: Approve" in approve_reason
    assert "t_review=0.09, t_block=0.64" in approve_reason
    assert "Rules fired: none" in approve_reason
    assert "Final decision: Approve." in approve_reason
    assert "escalated" not in approve_reason

    hit_r04 = rules.RuleHit(
        rule_id="R04",
        action=rules.REVIEW,
        reason=rules.RULE_DEFINITIONS["R04"].reason,
    )
    hit_r06 = rules.RuleHit(
        rule_id="R06",
        action=rules.REVIEW,
        reason=rules.RULE_DEFINITIONS["R06"].reason,
    )
    escalated_reason = predict.build_decision_reason(
        score=0.05,
        model_action=rules.APPROVE,
        final_action=rules.REVIEW,
        hits=[hit_r04, hit_r06],
        t_review=0.09,
        t_block=0.64,
    )
    assert "R04: Amount is more than three times" in escalated_reason
    assert "R06: Three or more failed PIN attempts" in escalated_reason
    assert "Final decision: Review (rules escalated model decision)." in escalated_reason

    block_reason = predict.build_decision_reason(
        score=0.9,
        model_action=rules.BLOCK,
        final_action=rules.BLOCK,
        hits=[],
        t_review=0.09,
        t_block=0.64,
    )
    assert "Model score 0.900000: Block" in block_reason
    assert "Final decision: Block." in block_reason


def test_predict_cli_end_to_end_preserves_input_order(tmp_path: Path) -> None:
    """The CLI writes the required columns in shuffled input order with reasons."""
    sample = pd.read_csv(config.DATA_SAMPLE_DIR / "new_transactions.csv")
    shuffled = sample.sample(frac=1.0, random_state=123).reset_index(drop=True)
    input_path = tmp_path / "new.csv"
    output_path = tmp_path / "decisions.csv"
    shuffled.to_csv(input_path, index=False)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.predict",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
        cwd=config.PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Scored 300 transactions" in completed.stdout
    assert "Approve=" in completed.stdout
    assert "Wrote" in completed.stdout

    decisions = pd.read_csv(output_path)
    assert list(decisions.columns) == config.PREDICTION_OUTPUT_COLUMNS
    assert len(decisions) == len(shuffled)
    assert decisions["transaction_id"].tolist() == shuffled["transaction_id"].tolist()
    assert set(decisions["decision"]).issubset(set(rules.DECISION_LABELS))
    assert (decisions["fraud_score"] >= 0).all()
    assert (decisions["fraud_score"] <= 1).all()
    assert (decisions["decision"] == rules.APPROVE).any()
    assert (decisions["decision"] != rules.APPROVE).any()
    for _, row in decisions.iterrows():
        fired = str(row["rules_fired"])
        reason = str(row["reason"])
        assert reason
        assert "Model score" in reason
        assert "Rules fired:" in reason
        assert "Final decision:" in reason
        if fired == "none":
            assert "Rules fired: none" in reason
        else:
            for rule_id in fired.split(","):
                assert rule_id in reason
                assert rules.RULE_DEFINITIONS[rule_id].reason in reason
        assert f"Final decision: {row['decision']}" in reason

    direct = predict.predict_dataframe(shuffled)
    pd.testing.assert_frame_equal(decisions, direct, check_dtype=False)


def test_prediction_input_validation_errors() -> None:
    """Missing columns, labels, bad types, duplicates and empty inputs fail clearly."""
    base = pd.read_csv(config.DATA_SAMPLE_DIR / "new_transactions.csv").head(3)

    with pytest.raises(predict.PredictionInputError, match="missing required columns.*amount"):
        predict.validate_prediction_frame(base.drop(columns=["amount"]))

    with_label = base.copy()
    with_label["is_fraud"] = False
    with pytest.raises(predict.PredictionInputError, match="label columns.*is_fraud"):
        predict.validate_prediction_frame(with_label)

    with_unexpected = base.copy()
    with_unexpected["notes"] = "hello"
    with pytest.raises(predict.PredictionInputError, match="unexpected columns.*notes"):
        predict.validate_prediction_frame(with_unexpected)

    bad_timestamp = base.copy()
    bad_timestamp.loc[0, "timestamp"] = "not-a-date"
    with pytest.raises(predict.PredictionInputError, match="timestamp.*valid datetimes"):
        predict.validate_prediction_frame(bad_timestamp)

    bad_amount = base.copy()
    bad_amount["amount"] = bad_amount["amount"].astype(object)
    bad_amount.loc[0, "amount"] = "abc"
    with pytest.raises(predict.PredictionInputError, match="amount.*numeric"):
        predict.validate_prediction_frame(bad_amount)

    negative_amount = base.copy()
    negative_amount.loc[0, "amount"] = -10
    with pytest.raises(predict.PredictionInputError, match="amount.*positive"):
        predict.validate_prediction_frame(negative_amount)

    bad_boolean = base.copy()
    bad_boolean["is_new_device"] = bad_boolean["is_new_device"].astype(object)
    bad_boolean.loc[0, "is_new_device"] = "maybe"
    with pytest.raises(predict.PredictionInputError, match="is_new_device.*boolean"):
        predict.validate_prediction_frame(bad_boolean)

    bad_type = base.copy()
    bad_type.loc[0, "txn_type"] = "crypto"
    with pytest.raises(predict.PredictionInputError, match="txn_type.*unknown value"):
        predict.validate_prediction_frame(bad_type)

    duplicate = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    with pytest.raises(predict.PredictionInputError, match="duplicate transaction_id"):
        predict.validate_prediction_frame(duplicate)

    with pytest.raises(predict.PredictionInputError, match="no transaction rows"):
        predict.validate_prediction_frame(base.iloc[0:0].copy())

    missing_optional = base.copy()
    missing_optional.loc[0, "channel"] = np.nan
    missing_optional.loc[0, "city"] = np.nan
    validated = predict.validate_prediction_frame(missing_optional)
    assert len(validated) == 3
    assert pd.isna(validated.loc[0, "channel"])
    assert pd.isna(validated.loc[0, "city"])


def test_cli_fails_clearly_for_bad_input_and_missing_files(tmp_path: Path) -> None:
    """The CLI reports a friendly error and exits nonzero on bad input."""
    sample = pd.read_csv(config.DATA_SAMPLE_DIR / "new_transactions.csv").head(2)
    bad_input = tmp_path / "bad.csv"
    sample.drop(columns=["amount"]).to_csv(bad_input, index=False)
    output_path = tmp_path / "decisions.csv"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.predict",
            "--input",
            str(bad_input),
            "--output",
            str(output_path),
        ],
        cwd=config.PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "Error:" in completed.stderr
    assert "missing required columns" in completed.stderr
    assert "amount" in completed.stderr
    assert not output_path.exists()

    with pytest.raises(FileNotFoundError, match="Prediction input file not found"):
        predict.read_prediction_csv(tmp_path / "absent.csv")
    with pytest.raises(FileNotFoundError, match="History snapshot not found"):
        predict.load_history_snapshot(tmp_path / "absent_snapshot.csv")
    with pytest.raises(FileNotFoundError, match="Frozen model not found"):
        predict.load_model(tmp_path / "absent_model.joblib")


def test_history_snapshot_rejects_labels_and_bad_thresholds(tmp_path: Path) -> None:
    """Label columns in a snapshot and invalid thresholds are rejected clearly."""
    snapshot = pd.read_csv(config.HISTORY_SNAPSHOT_PATH).head(3)
    snapshot["is_fraud"] = False
    bad_snapshot_path = tmp_path / "snapshot_with_label.csv"
    snapshot.to_csv(bad_snapshot_path, index=False)
    with pytest.raises(predict.PredictionInputError, match="label-free.*is_fraud"):
        predict.load_history_snapshot(bad_snapshot_path)

    bad_thresholds_path = tmp_path / "thresholds.json"
    bad_thresholds_path.write_text(
        json.dumps({"t_review": 0.5, "t_block": 0.4}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="t_block > t_review"):
        predict.load_thresholds(bad_thresholds_path)
