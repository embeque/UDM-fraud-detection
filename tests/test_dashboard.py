"""Tests for the Streamlit dashboard helpers and app views."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config, dashboard, predict


@pytest.fixture(scope="module")
def artifacts() -> tuple[object, dict[str, object], pd.DataFrame]:
    """Load the frozen model, thresholds and history snapshot once for tests."""
    return predict.load_scoring_artifacts()


def _sample_frame(name: str, with_labels: bool = True) -> pd.DataFrame:
    """Read one of the committed sample files for dashboard tests."""
    frame = predict.read_prediction_csv(config.DATA_SAMPLE_DIR / name)
    if with_labels:
        return frame
    return frame[predict.PREDICTION_INPUT_COLUMNS].copy()


def _app() -> AppTest:
    """Create an AppTest instance for src/dashboard.py."""
    return AppTest.from_file(
        str((config.PROJECT_ROOT / "src" / "dashboard.py").resolve()),
        default_timeout=120,
    )


def _metric_values(at: AppTest) -> dict[str, str]:
    """Return displayed metric labels mapped to their string values."""
    return {metric.label: str(metric.value) for metric in at.metric}


def test_parse_label_series_accepts_booleans_numbers_and_text() -> None:
    """Labels parse from booleans, 0/1 numbers and yes/no style text."""
    series = pd.Series([True, False, 1, 0, "true", "False", "yes", "no", "1", "0"])
    parsed = dashboard.parse_label_series(series)
    assert parsed.tolist() == [True, False, True, False, True, False, True, False, True, False]
    assert parsed.dtype == bool

    with pytest.raises(predict.PredictionInputError, match="True/False"):
        dashboard.parse_label_series(pd.Series([True, "maybe"]))
    with pytest.raises(predict.PredictionInputError, match="missing"):
        dashboard.parse_label_series(pd.Series([True, None]))


def test_extract_optional_labels_removes_label_columns_and_keeps_labels() -> None:
    """Label columns are separated from input and never passed to scoring."""
    frame = _sample_frame("transactions_sample.csv", with_labels=True)
    input_frame, labels = dashboard.extract_optional_labels(frame)
    assert labels is not None
    assert len(labels) == len(frame) == config.SAMPLE_SIZE
    assert int(labels.sum()) == 9
    for column in config.LABEL_COLUMNS:
        assert column not in input_frame.columns
    assert list(input_frame.columns) == predict.PREDICTION_INPUT_COLUMNS

    unlabeled = _sample_frame("new_transactions.csv", with_labels=False)
    input_unlabeled, no_labels = dashboard.extract_optional_labels(unlabeled)
    assert no_labels is None
    assert list(input_unlabeled.columns) == predict.PREDICTION_INPUT_COLUMNS


def test_dashboard_scoring_matches_predict_shared_path(
    artifacts: tuple[object, dict[str, object], pd.DataFrame],
) -> None:
    """Dashboard scoring equals predict.predict_dataframe on the same rows."""
    model, thresholds, snapshot = artifacts
    labeled = _sample_frame("transactions_sample.csv", with_labels=True)
    scored = dashboard.score_uploaded_frame(labeled, model, thresholds, snapshot)
    assert scored.labels is not None
    assert len(scored.validated) == len(scored.decisions) == config.SAMPLE_SIZE
    assert list(scored.decisions.columns) == config.PREDICTION_OUTPUT_COLUMNS

    raw_input = labeled[predict.PREDICTION_INPUT_COLUMNS].copy()
    expected = predict.predict_dataframe(raw_input)
    pd.testing.assert_frame_equal(scored.decisions, expected)
    counts = scored.decisions["decision"].value_counts().to_dict()
    assert counts == {"Approve": 269, "Review": 24, "Block": 7}

    table = dashboard.build_decision_table(scored)
    assert len(table) == config.SAMPLE_SIZE
    assert list(table.columns) == [
        "transaction_id",
        "timestamp",
        "txn_type",
        "amount",
        "fraud_score",
        "decision",
        "rules_fired",
        "reason",
        "actual_is_fraud",
    ]
    assert int(table["actual_is_fraud"].sum()) == 9
    assert table["transaction_id"].tolist() == raw_input["transaction_id"].tolist()


def test_chart_data_counts_flagged_by_hour_and_category_with_and_without_labels(
    artifacts: tuple[object, dict[str, object], pd.DataFrame],
) -> None:
    """Chart helpers aggregate flagged rows and actual fraud when labels exist."""
    model, thresholds, snapshot = artifacts
    labeled = _sample_frame("transactions_sample.csv", with_labels=True)
    scored = dashboard.score_uploaded_frame(labeled, model, thresholds, snapshot)

    hour_data = dashboard.build_hour_chart_data(scored)
    category_data = dashboard.build_category_chart_data(scored)
    assert list(hour_data.index) == list(range(24))
    assert list(hour_data.columns) == ["Flagged", "Actual fraud"]
    flagged_count = int(scored.decisions["decision"].ne("Approve").sum())
    assert flagged_count == 31
    assert int(hour_data["Flagged"].sum()) == flagged_count
    assert int(hour_data["Actual fraud"].sum()) == 9
    assert int(category_data["Flagged"].sum()) == flagged_count
    assert int(category_data["Actual fraud"].sum()) == 9
    assert list(category_data.index) == [
        name for name in config.TXN_TYPES if name in set(scored.validated["txn_type"])
    ]

    hours = pd.to_datetime(scored.validated["timestamp"]).dt.hour
    hour_frame = pd.DataFrame(
        {
            "hour": hours.to_numpy(),
            "flag": scored.decisions["decision"].ne("Approve").astype(int),
        }
    )
    expected_hour = (
        hour_frame.groupby("hour")["flag"]
        .sum()
        .reindex(range(24), fill_value=0)
    )
    assert hour_data["Flagged"].tolist() == expected_hour.tolist()
    assert int(expected_hour.sum()) == flagged_count

    unlabeled = _sample_frame("new_transactions.csv", with_labels=False)
    scored_unlabeled = dashboard.score_uploaded_frame(
        unlabeled, model, thresholds, snapshot
    )
    assert scored_unlabeled.labels is None
    hour_unlabeled = dashboard.build_hour_chart_data(scored_unlabeled)
    category_unlabeled = dashboard.build_category_chart_data(scored_unlabeled)
    assert list(hour_unlabeled.columns) == ["Flagged"]
    assert list(category_unlabeled.columns) == ["Flagged"]
    assert int(hour_unlabeled["Flagged"].sum()) == flagged_count
    assert int(category_unlabeled["Flagged"].sum()) == flagged_count


def test_read_uploaded_csv_validates_and_raises_friendly_errors() -> None:
    """Uploaded CSV bytes are read with string IDs and bad files fail clearly."""
    data = (config.DATA_SAMPLE_DIR / "transactions_sample.csv").read_bytes()
    frame = dashboard.read_uploaded_csv(data)
    assert len(frame) == config.SAMPLE_SIZE
    assert pd.api.types.is_string_dtype(frame["transaction_id"])
    assert frame["transaction_id"].iloc[0] == "TXN000218"

    with pytest.raises(predict.PredictionInputError, match="empty"):
        dashboard.read_uploaded_csv(b"")
    with pytest.raises(predict.PredictionInputError, match="empty"):
        dashboard.read_uploaded_csv(b"   \n")
    with pytest.raises(predict.PredictionInputError, match="not a UTF-8"):
        dashboard.read_uploaded_csv(b"\xff\xfe\x00a")
    with pytest.raises(predict.PredictionInputError, match="could not be parsed"):
        dashboard.read_uploaded_csv(b'a,b\n"unclosed,1\n')


def test_single_transaction_frame_scores_with_shared_path_and_shows_rules(
    artifacts: tuple[object, dict[str, object], pd.DataFrame],
) -> None:
    """The single-transaction helper scores via the frozen model and rules."""
    model, thresholds, snapshot = artifacts
    default_values = {
        "transaction_id": "TXN_DASH_0001",
        "timestamp": "2026-04-01 12:00:00",
        "customer_id": "C9999",
        "receiver_id": "M001",
        "txn_type": "transfer",
        "channel": "app",
        "city": config.CITIES[0],
        "kyc_level": "basic",
        "amount": 1000.0,
        "balance_before": 5000.0,
        "device_id": "D9999",
        "is_new_device": False,
        "is_new_receiver": False,
        "failed_pin_attempts": 0,
        "account_age_days": 100,
    }
    frame = dashboard.build_single_transaction_frame(default_values)
    assert list(frame.columns) == predict.PREDICTION_INPUT_COLUMNS
    scored = dashboard.score_uploaded_frame(frame, model, thresholds, snapshot)
    expected = predict.predict_dataframe(frame)
    pd.testing.assert_frame_equal(scored.decisions, expected)
    row = scored.decisions.iloc[0]
    assert row["decision"] == "Approve"
    assert row["rules_fired"] == "none"
    assert "Model score 0.010000: Approve" in row["reason"]
    assert "Final decision: Approve" in row["reason"]

    suspicious = dict(default_values)
    suspicious.update(
        {
            "transaction_id": "TXN_DASH_0002",
            "amount": 50_000.0,
            "balance_before": 60_000.0,
            "is_new_device": True,
            "is_new_receiver": True,
            "failed_pin_attempts": 3,
            "account_age_days": 2,
        }
    )
    suspicious_frame = dashboard.build_single_transaction_frame(suspicious)
    suspicious_scored = dashboard.score_uploaded_frame(
        suspicious_frame, model, thresholds, snapshot
    )
    suspicious_row = suspicious_scored.decisions.iloc[0]
    fired = set(str(suspicious_row["rules_fired"]).split(","))
    assert {"R05", "R06", "R08"}.issubset(fired)
    assert suspicious_row["decision"] in {"Review", "Block"}
    assert "Rules fired:" in suspicious_row["reason"]
    assert "R05" in suspicious_row["reason"]


def test_dashboard_app_starts_and_single_form_scores() -> None:
    """The Streamlit app starts and the default single entry shows decision, score and reason."""
    at = _app().run()
    assert not at.exception
    assert [title.value for title in at.title] == ["Mobile Wallet Fraud Detection"]
    assert len(at.tabs) == 2
    assert any("Review threshold: 0.09" in item.value for item in at.sidebar.markdown)

    submit_buttons = [button for button in at.button if button.label == "Score transaction"]
    assert len(submit_buttons) == 1
    at.button(key=submit_buttons[0].key).click().run()
    assert not at.exception
    metrics = _metric_values(at)
    assert metrics["Decision"] == "Approve"
    assert metrics["Fraud score"] == "0.010000"
    assert metrics["Rules fired"] == "none"
    assert any(
        "Model score 0.010000: Approve (t_review=0.09, t_block=0.64)" in item.value
        for item in at.info
    )


def test_dashboard_app_upload_with_labels_renders_results_and_charts() -> None:
    """Uploading the labelled sample shows metrics, both charts and actual fraud."""
    at = _app().run()
    csv_bytes = (config.DATA_SAMPLE_DIR / "transactions_sample.csv").read_bytes()
    at.file_uploader(key="csv_upload").set_value(
        ("transactions_sample.csv", csv_bytes, "text/csv")
    ).run()
    assert not at.exception
    assert not at.error
    metrics = _metric_values(at)
    assert metrics["Transactions"] == "300"
    assert metrics["Approve"] == "269"
    assert metrics["Review"] == "24"
    assert metrics["Block"] == "7"
    assert metrics["Rows with a rule"] == "25"
    assert metrics["Actual fraud rows"] == "9"
    assert len(at.dataframe) == 1
    assert len(at.get("vega_lite_chart")) == 2
    labels = [metric.label for metric in at.metric]
    assert "Actual fraud rows" in labels
    subheaders = [item.value for item in at.subheader]
    assert "Flagged transactions by hour" in subheaders
    assert "Flagged transactions by category" in subheaders


def test_dashboard_app_upload_without_labels_omits_actual_fraud() -> None:
    """An upload without label columns is scored and charts only flagged rows."""
    at = _app().run()
    csv_bytes = (config.DATA_SAMPLE_DIR / "new_transactions.csv").read_bytes()
    at.file_uploader(key="csv_upload").set_value(
        ("new_transactions.csv", csv_bytes, "text/csv")
    ).run()
    assert not at.exception
    assert not at.error
    metrics = _metric_values(at)
    assert metrics["Transactions"] == "300"
    assert metrics["Approve"] == "269"
    assert metrics["Review"] == "24"
    assert metrics["Block"] == "7"
    assert "Actual fraud rows" not in metrics
    assert len(at.get("vega_lite_chart")) == 2


def test_dashboard_app_bad_upload_shows_friendly_error() -> None:
    """Bad input shows a friendly error instead of crashing the app."""
    at = _app().run()
    bad_csv = b"transaction_id,timestamp\nTXN1,2026-04-01 12:00:00\n"
    at.file_uploader(key="csv_upload").set_value(
        ("bad.csv", bad_csv, "text/csv")
    ).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Could not score the uploaded CSV:" in at.error[0].value
    assert "missing required columns" in at.error[0].value

    bad_label_csv = (
        (config.DATA_SAMPLE_DIR / "transactions_sample.csv")
        .read_text(encoding="utf-8")
        .replace("False,none", "maybe,none", 1)
        .encode("utf-8")
    )
    at.file_uploader(key="csv_upload").set_value(
        ("bad_label.csv", bad_label_csv, "text/csv")
    ).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Column 'is_fraud' row 1 must be True/False" in at.error[0].value


def test_saved_dashboard_demo_results_match_helpers(
    artifacts: tuple[object, dict[str, object], pd.DataFrame],
) -> None:
    """The saved Level 2 demo results file matches real dashboard helper output."""
    model, thresholds, snapshot = artifacts
    path = config.RESULTS_DIR / "dashboard_demo.json"
    assert path.exists()
    saved = json.loads(path.read_text(encoding="utf-8"))
    frame = _sample_frame("transactions_sample.csv", with_labels=True)
    scored = dashboard.score_uploaded_frame(frame, model, thresholds, snapshot)
    hour_data = dashboard.build_hour_chart_data(scored)
    category_data = dashboard.build_category_chart_data(scored)
    assert saved["upload_rows"] == len(scored.decisions) == 300
    assert saved["decision_counts"] == {
        "Approve": 269,
        "Review": 24,
        "Block": 7,
    }
    assert saved["rows_with_rule"] == int(
        scored.decisions["rules_fired"].ne("none").sum()
    )
    assert saved["flagged_rows"] == int(
        scored.decisions["decision"].ne("Approve").sum()
    )
    assert saved["actual_fraud_rows_from_labels"] == int(scored.labels.sum())
    assert saved["hour_chart_flagged_sum"] == int(hour_data["Flagged"].sum())
    assert saved["hour_chart_actual_fraud_sum"] == int(
        hour_data["Actual fraud"].sum()
    )
    assert saved["category_chart_flagged_sum"] == int(category_data["Flagged"].sum())
    assert saved["category_chart_actual_fraud_sum"] == int(
        category_data["Actual fraud"].sum()
    )
    default_row = saved["single_transaction_default"]
    assert default_row["decision"] == "Approve"
    assert default_row["fraud_score"] == 0.01
    assert default_row["rules_fired"] == "none"
    assert default_row["reason"] == (
        "Model score 0.010000: Approve (t_review=0.09, t_block=0.64). "
        "Rules fired: none. Final decision: Approve."
    )
    suspicious_row = saved["single_transaction_suspicious"]
    assert suspicious_row["decision"] == "Block"
    assert suspicious_row["fraud_score"] == 0.86
    assert suspicious_row["rules_fired"] == "R05,R06,R08"
