"""Compute the held-out false-positive-rate fairness table for the report.

The frozen model and thresholds are applied to the held-out test split. For
each group (city, channel and account age group), the false-positive rate is
the share of legitimate transactions in that group that were flagged as
Review or Block. No model or threshold is changed by this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config, decision, evaluate, pipeline, train  # noqa: E402


def group_labels(test_frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Return group labels for city, channel and account age fairness views."""
    city = test_frame["city"].fillna("missing").astype(str)
    channel = test_frame["channel"].fillna("missing").astype(str)
    account_age = test_frame["account_age_days"].astype(float)
    age_group = pd.Series(
        [
            "new (<7 days)" if age < 7 else "established (>=7 days)"
            for age in account_age
        ],
        index=test_frame.index,
    )
    return {"city": city, "channel": channel, "account_age": age_group}


def compute_fairness_table(test_frame: pd.DataFrame) -> pd.DataFrame:
    """Return legitimate rows, flagged legitimate rows and FPR per group."""
    frozen_pipeline = joblib.load(config.FINAL_MODEL_PATH)
    with open(config.DECISION_THRESHOLDS_PATH, encoding="utf-8") as handle:
        thresholds = json.load(handle)
    t_review = float(thresholds["t_review"])
    t_block = float(thresholds["t_block"])

    test_features, test_target = pipeline.split_features_target(test_frame)
    target = test_target.to_numpy(dtype=int)
    scores = evaluate.positive_class_scores(frozen_pipeline, test_features)
    _hits, rule_codes = decision.evaluate_rules_frame(test_features)
    model_codes = decision.model_decision_codes(
        scores, t_review=t_review, t_block=t_block
    )
    combined_codes = decision.combine_decision_codes(model_codes, rule_codes)
    flagged = combined_codes > 0
    legitimate = target == 0

    rows: list[dict[str, Any]] = []
    for dimension, labels in group_labels(test_frame).items():
        for value in sorted(labels.unique()):
            in_group = labels.to_numpy() == value
            legit_in_group = legitimate & in_group
            legit_rows = int(legit_in_group.sum())
            flagged_legit = int((legit_in_group & flagged).sum())
            fpr = flagged_legit / legit_rows if legit_rows else float("nan")
            rows.append(
                {
                    "dimension": dimension,
                    "group": value,
                    "legitimate_rows": legit_rows,
                    "legit_flagged": flagged_legit,
                    "false_positive_rate": round(fpr, 4),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Write reports/results/test_fairness_fpr.csv from the frozen system."""
    raw = train.load_raw_dataset(config.DATA_GENERATED_DIR / "transactions.csv")
    model_frame = pipeline.build_model_frame(raw)
    _train_frame, _validation_frame, test_frame = pipeline.split_model_frame(
        model_frame, seed=config.SEED
    )
    table = compute_fairness_table(test_frame)
    output_path = config.RESULTS_DIR / "test_fairness_fpr.csv"
    table.to_csv(output_path, index=False)
    print(f"Wrote {output_path} ({len(table)} rows)")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
