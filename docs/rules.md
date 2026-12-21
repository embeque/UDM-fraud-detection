# Business rules, decision logic and cost analysis (Phase 4, Experiment A)

All thresholds, costs and model choice in this file are saved by
`python -m src.decision` (validation split only) and
`python -m src.train --final` (held-out test split using the frozen artifacts). The
source of each number is a file under `reports/results/` or `models/thresholds.json`.

## Model choice and freezing

- Chosen model: **Random Forest** with `class_weight=None` (no class weights).
  From `reports/results/validation_hyperparameters.csv` the cross-validated
  parameters chosen on the training split are `max_depth=None`,
  `n_estimators=100`. It had the highest validation PR-AUC (0.8798) in the
  Phase 3 study.
- Decision threshold search ran on the validation split only, over a grid from
  0.00 to 1.00 in steps of 0.01, with `t_review < t_block`. Ties on equal cost
  prefer fewer flagged rows, then lower thresholds.
- Before scoring the test split:
  - the fitted pipeline was saved to `models/random_forest_pipeline.joblib`;
  - thresholds, rule thresholds, cost assumptions and metadata were saved to
    `models/thresholds.json` with `"frozen_before_test": true`.
- Frozen combined-system thresholds:
  **`t_review = 0.09`, `t_block = 0.64`**.
- Validation search for "model only" selected the same pair (`0.09`, `0.64`).
- The held-out test split was scored once, afterwards, with these frozen
  artifacts; nothing was tuned on test.

## Decision logic

For a model score `s`:

- `s >= t_block` -> **Block**
- `t_review <= s < t_block` -> **Review**
- `s < t_review` -> **Approve**

Rules R01-R09 are pure functions in `src/rules.py`. Each returns either no hit
or a hit containing the rule ID, action (Review or Block) and a plain-English
reason. The final decision is the **most severe** action among the model decision
and all fired rules (`Approve = 0 < Review = 1 < Block = 2`). Rules can only
escalate; they never make a decision less severe. The `reason` lists every fired
rule ID with its text and the model score against the thresholds; approved rows
also receive a reason stating no rule fired and the score was below `t_review`.
Unit tests prove ordering, precedence, reasons and rule boundaries.

R09 did not fire on the generated data (maximum new-receiver
`amount_to_balance` is 0.8972, just below 0.9). R08 had 0 validation hits and 1
test hit. All other rules fired on both validation and test. R09 is exercised by
unit tests and remains a safety rule.

## Rules table

Threshold values are constants in `src/config.py` and frozen in
`models/thresholds.json`.

| ID | Condition (code) | Action | Plain-English reason | Main false-positive risk |
|---|---|---|---|---|
| R01 | `txn_type == transfer` and `txn_count_10min >= 5` | Block | Five or more transfers in the last 10 minutes (velocity burst). | Eid or salary-day distributions to several family members. |
| R02 | `is_new_device` and `amount_to_cust_avg > 3` | Block | New device making a payment more than three times the customer's usual amount. | Genuine new phone plus a large purchase such as rent or fees. |
| R03 | `is_night` and `txn_type == transfer` and `amount >= 50000` | Review | Night-time transfer of PKR 50,000 or more. | Family emergency transfer at night. |
| R04 | `amount_to_cust_avg > 3` | Review | Amount is more than three times the customer's usual transaction. | Rent, fees or another large planned payment. |
| R05 | `is_new_device` and `is_new_receiver` | Review | New device sending to a receiver this customer has never paid. | Genuine new phone and a new payee at the same time. |
| R06 | `failed_pin_attempts >= 3` | Review | Three or more failed PIN attempts before this transaction. | Forgetful user retrying a PIN. |
| R07 | `txn_type == transfer` and `distinct_senders_to_receiver_24h >= 10` | Review | Ten or more different senders paid this receiver in the last 24 hours. | Committee or charity collector receiving many small payments. |
| R08 | `account_age_days < 7` and `amount >= 20000` | Review | Transfer of PKR 20,000 or more from an account younger than seven days. | Genuine new user making a large payment. |
| R09 | `txn_type in {transfer, cash_out}` and `is_new_receiver` and `amount_to_balance >= 0.9` | Review | New receiver receiving 90% or more of the balance by transfer or cash-out. | User emptying the wallet to a genuine new receiver. |

Rule hit counts on validation and test (from
`reports/results/validation_rule_hit_counts.csv` and
`reports/results/test_rule_hit_counts.csv`):

| Rule | Action | Validation hits | Test hits |
|---|---|---:|---:|
| R01 | Block | 14 | 20 |
| R02 | Block | 24 | 21 |
| R03 | Review | 49 | 74 |
| R04 | Review | 190 | 206 |
| R05 | Review | 65 | 62 |
| R06 | Review | 118 | 85 |
| R07 | Review | 10 | 10 |
| R08 | Review | 0 | 1 |
| R09 | Review | 0 | 0 |

Rows with at least one rule hit: 353 of 6,000 validation rows (5.88%) and 348 of
6,000 test rows (5.80%).

## Cost table (stated assumptions, PKR)

Assumptions live in `src/config.py`; these are the same values saved in
`models/thresholds.json`.

| Actual class | Final decision | Cost (PKR) | Explanation |
|---|---|---:|---|
| Fraud | Approve | transaction `amount` | Missed fraud loss |
| Fraud | Review | 100 | Reviewer catches it; review effort |
| Fraud | Block | 0 | No loss, no manual review |
| Legitimate | Approve | 0 | Normal transaction |
| Legitimate | Review | 100 | Manual review effort |
| Legitimate | Block | 500 | Customer harm, support and resolution cost |

Review cost is tested at 50 / 100 / 200 PKR in the sensitivity analysis by
re-running the same validation threshold search with fraud and legitimate review
costs both set to the tested value. The legitimate block cost remains 500 PKR.

## Validation cost and threshold search results

From `reports/results/validation_decision_comparison.csv` (positive = Review or
Block; validation split has 6,000 rows, 120 fraud):

| System | t_review | t_block | Total cost (PKR) | Flagged precision | Flagged recall | Flagged F1 | Approve | Review | Block | Review rate | Block rate | Missed fraud |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Approve everything | n/a | n/a | 3,016,621 | 0.0000 | 0.0000 | 0.0000 | 6000 | 0 | 0 | 0.0000 | 0.0000 | 120 |
| Rules only | n/a | n/a | 118,118 | 0.2635 | 0.7750 | 0.3932 | 5647 | 315 | 38 | 0.0525 | 0.0063 | 27 |
| Model only | 0.09 | 0.64 | 35,896 | 0.4556 | 0.9833 | 0.6227 | 5741 | 196 | 63 | 0.0327 | 0.0105 | 2 |
| Model + rules | 0.09 | 0.64 | 50,911 | 0.2680 | 0.9917 | 0.4220 | 5556 | 376 | 68 | 0.0627 | 0.0113 | 1 |

Under these assumptions, the compulsory rules increase validation cost relative
to model only (because they escalate some legitimate rows) while catching one
more fraud row (recall 98.33% -> 99.17%). Even model + rules costs far less
than approve everything. The chosen thresholds minimise the combined model +
rules cost, so the validation search itself selected `(0.09, 0.64)`.

### Sensitivity to review cost (validation, combined system re-optimised)

From `reports/results/review_cost_sensitivity.csv`:

| Review cost (PKR) | t_review | t_block | Total cost (PKR) | Flagged precision | Flagged recall | Review count | Block count | Review rate | Block rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.02 | 0.70 | 31,500 | 0.1849 | 1.0000 | 590 | 59 | 0.0983 | 0.0098 |
| 100 | 0.09 | 0.64 | 50,911 | 0.2680 | 0.9917 | 376 | 68 | 0.0627 | 0.0113 |
| 200 | 0.09 | 0.47 | 87,411 | 0.2680 | 0.9917 | 333 | 111 | 0.0555 | 0.0185 |

As review becomes cheaper the system reviews more rows; as it becomes more
expensive it moves the block threshold down and blocks more rows while reviewing
fewer.

## Held-out test results with frozen model and thresholds

From `reports/results/test_decision_comparison.csv` (test split has 6,000 rows,
120 fraud, never scored before freezing):

| System | t_review | t_block | Total cost (PKR) | Flagged precision | Flagged recall | Flagged F1 | Approve | Review | Block | Review rate | Block rate | Missed fraud |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Approve everything | n/a | n/a | 3,633,297 | 0.0000 | 0.0000 | 0.0000 | 6000 | 0 | 0 | 0.0000 | 0.0000 | 120 |
| Rules only | n/a | n/a | 164,378 | 0.2644 | 0.7667 | 0.3932 | 5652 | 307 | 41 | 0.0512 | 0.0068 | 28 |
| Model only | 0.09 | 0.64 | 60,397 | 0.4145 | 0.9500 | 0.5772 | 5725 | 207 | 68 | 0.0345 | 0.0113 | 6 |
| Model + rules | 0.09 | 0.64 | 62,817 | 0.2698 | 0.9667 | 0.4218 | 5570 | 356 | 74 | 0.0593 | 0.0123 | 4 |

On held-out test, model + rules catches 2 more fraud rows than model only
(116 vs 114 flagged out of 120) while flagging 314 legitimate rows instead of
161 (FP), at 4.0% higher cost (PKR +2,420). Rules only catches 92 of 120 fraud
rows at a cost of PKR 164,378. Approve everything would miss PKR 3,633,297 of
test fraud.

All 18 held-out test result rows (baselines, supervised models with both class
weight settings at 0.5 and validation-tuned thresholds, Isolation Forest, Rules
only and Model + rules) are in `reports/results/test_results.csv` with columns
`experiment, model, imbalance_method, threshold, precision, recall, f1, pr_auc,
tn, fp, fn, tp`. Rules only has no ranking score, so its `pr_auc` is blank; for
Model + rules, `pr_auc` is the chosen Random Forest's threshold-free score
(0.8142) while precision/recall/F1/counts use Review or Block as positive.

Chosen Random Forest test metrics at its validation-tuned F1 threshold 0.4
(from `test_results.csv`): precision 0.6772, recall 0.7167, F1 0.6964, PR-AUC
0.8142 (down from 0.8798 validation; no near-perfect warning).

## Decision plots

- `reports/figures/validation_cost_vs_threshold.png`: validation cost against
  `t_review` (with `t_block` fixed) and against `t_block` (with `t_review`
  fixed) for the combined system; red dashed lines mark the frozen thresholds.
- `reports/figures/test_precision_recall_curve.png`: held-out test PR curve of
  the frozen Random Forest, random baseline and operating points for rules only
  and model + rules.
- `reports/figures/test_confusion_matrices.png`: held-out test confusion
  matrices for model only and model + rules (positive = Review or Block).
