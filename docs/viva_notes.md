# Viva notes and demo script

These notes are a study guide for the individual viva. Every number matches the
saved files under `reports/results/` and the frozen artifacts under `models/`.
Do not claim anything that is not in the report or files.

## 1. What the project does in one paragraph

The project is a fraud and suspicious-transaction detection system for a mobile
wallet. Experiment A generates a reproducible synthetic dataset with 30,000
transactions, 500 customers and 600 fraud rows (2.00%) across five fraud
patterns. Causal history features and a leakage-free scikit-learn pipeline train
and compare a majority baseline, a single ratio rule, Logistic Regression,
Decision Tree, Random Forest and Isolation Forest. Rules R01-R09 and the model
score are combined into Approve / Review / Block, with thresholds chosen on a
validation split by a cost model. The frozen system is evaluated once on a
held-out test split, exposed through `predict.py` and a Streamlit dashboard, and
repeated as a benchmark on the public PaySim dataset with leakage columns
excluded.

## 2. Files: what each one does and why

| File | What it does | Why it exists |
|---|---|---|
| `src/config.py` | Central paths, seed, generator defaults, model settings, rule thresholds, cost assumptions, frozen artifact paths. | Keeps constants in one place so there are no hidden magic numbers or hard-coded absolute paths. |
| `src/generator.py` | Generates the seeded synthetic wallet dataset with 17 raw columns, warm-up device/receiver history, balanced balances, five fraud patterns, suspicious legitimate activity and ~1% missing city/channel. | Produces reproducible, realistic, licence-free data for Experiment A (L1-L2). Same seed gives identical CSV bytes. |
| `src/features.py` | Builds the 12 causal engineered features and the custom `TimeFeatureTransformer`. | One shared feature definition avoids train/serve skew and leakage: history uses only current and earlier rows, never labels. |
| `src/pipeline.py` | Prepares the model frame, stratified 60/20/20 split, `ColumnTransformer` (time features, median/mode imputation, scaling, one-hot encoding), model factories and the label-free snapshot helper. | All preprocessing is inside a scikit-learn `Pipeline` fitted on training data only (L6-L7). |
| `src/evaluate.py` | Fraud-class metrics (precision, recall, F1, PR-AUC, confusion counts), threshold tuning, result-table helpers and PR-curve points. | Gives imbalanced-data metrics instead of accuracy and keeps result schemas consistent. |
| `src/rules.py` | Nine pure business rules R01-R09, each returning no hit or a hit with ID, action, reason and false-positive risk, plus metadata and helpers. | Encodes scenario knowledge transparently; pure functions are easy to test and explain (L10). |
| `src/decision.py` | Combines model and rule codes (rules can only escalate), cost table, validation threshold search, system comparison, review-cost sensitivity, cost plot and freezing the model/thresholds/snapshot. | Turns scores and rules into Approve / Review / Block with cost-based thresholds (L11). |
| `src/train.py` | Runs the validation study, hyperparameter search, baseline models, model selection and, with `--final`, the single held-out test evaluation using frozen artifacts. | Provides reproducible model comparison and enforces validation-only tuning (L7-L9). |
| `src/predict.py` | Loads frozen artifacts, validates a new CSV, merges new rows with the saved past snapshot in time order, computes shared features and writes `transaction_id, fraud_score, decision, rules_fired, reason`. Also exposes shared scoring functions used by the dashboard. | Scores new transactions safely without labels, with cold-start handling and explanations (L12). |
| `src/dashboard.py` | Streamlit app with CSV upload and single-transaction form, showing decision, score, rules/reason, table and flagged-by-hour/category charts (plus actual fraud when labels exist). | Level 2 option A; calls the same scoring path as `predict.py` so logic is not duplicated (A1). |
| `src/benchmark.py` | PaySim loader and pipeline repeat with explicit dtypes, excluded balance columns, causal destination history, 1,000,000-row stratified sample, validation-only selection and held-out test. | Experiment B validates the approach on a public benchmark without replacing the generator (L4). |
| `tests/` | 106 pytest tests covering generator, features, pipeline, rules, decisions, evaluation, predict, benchmark, dashboard and setup. | Proves each component and rule, including boundaries, causality, leakage exclusion, cost, bad inputs and UI helpers (L13). |
| `scripts/fairness_fpr.py` | Computes the held-out false-positive-rate table by city, channel and account age using the frozen system. | Makes the fairness table in the report traceable to code output instead of hand calculation. |
| `notebooks/fraud_analysis.ipynb` | Executed notebook with EDA, validation, rules/cost, test, benchmark and dashboard sections importing `src/` logic. | Satisfies the “notebook runs top to bottom and imports from `src/`” requirement (R4); 62 cells, 0 errors, 14 figures. |
| `reports/report.md`, `reports/report.pdf` | Full report with every D3 section, figures and tables. | Main written deliverable; PDF built with pandoc and typst. |
| `reports/results/`, `reports/figures/` | Saved CSV/JSON outputs and captioned PNG figures from real runs. | Every report number is traceable to a result file. |
| `models/` | Frozen Random Forest pipeline, thresholds JSON and label-free history snapshot; PaySim frozen thresholds. | Enables reproducible test evaluation and `predict.py` scoring. Never retuned on test. |
| `docs/` | Data dictionary, rules, test table, ethics, AI declaration, these viva notes. | Supporting documentation for L3, L13, L15, R6 and viva preparation. |

## 3. Likely viva questions and short answers

**Q: Why PR-AUC instead of accuracy?**
The data is imbalanced: 600 fraud rows out of 30,000 (2.00%, 49:1). A model that
always predicts legitimate gets 98% accuracy but catches zero fraud. PR-AUC
focuses on the fraud (positive) class and is threshold-free; we also report
precision, recall, F1 and confusion counts at chosen thresholds. On test the
frozen Random Forest has PR-AUC 0.8142, precision 0.6772 and recall 0.7167 at
threshold 0.40, while the majority baseline has 0.0000 fraud recall and PR-AUC
0.0200.

**Q: How do you prevent data leakage?**
All history features are causal and computed in one shared module before
splitting, using only the current and earlier rows and never `is_fraud` or
`fraud_pattern`. Imputation, scaling and one-hot encoding live inside a pipeline
fitted on training data only. IDs, raw timestamp and labels never enter the model
matrix. The training single-feature AUC screen has a maximum of 0.9043
(`amount_sum_1h`), below the 0.95 warning limit, and validation PR-AUC is 0.8798
(maximum), below the 0.98 near-perfect warning. We froze the model and thresholds
before touching test.

**Q: What do class weights do, and what did you find?**
`class_weight="balanced"` makes misclassifying the rare fraud class more
expensive during training. It changes the default operating point strongly:
Logistic Regression recall at threshold 0.5 rises from 0.5583 to 0.9583 but
precision falls from 0.7701 to 0.3979 and PR-AUC falls from 0.7217 to 0.6725.
Random Forest is more stable (PR-AUC 0.8798 to 0.8754). Tuning the threshold
moves precision/recall without changing PR-AUC. We chose Random Forest without
class weights because it had the best validation PR-AUC and simpler probability
scores.

**Q: How does Isolation Forest work here, and why is it weaker?**
It is fitted without labels using only features; the anomaly score is
`-score_samples` (higher means more anomalous) and its threshold is tuned on
validation. It is weaker because it does not know which historical rows are
fraud and treats all unusual behaviour as suspicious. Validation PR-AUC is
0.3577 and test PR-AUC is 0.3015, below the supervised Random Forest (0.8798
validation, 0.8142 test).

**Q: How did you choose the thresholds and the final decision rule?**
Model score `s` gives Block if `s >= t_block`, Review if
`s >= t_review`, otherwise Approve. Rules produce Review or Block hits and the
final decision is the most severe of the model and rules (rules can only
escalate). We grid-searched `t_review < t_block` on the validation split only,
minimising total cost from the stated table (fraud approved = amount, review =
100 PKR, legitimate block = 500 PKR). This froze `t_review = 0.09` and
`t_block = 0.64` before test. Test results: combined precision 0.2698, recall
0.9667, F1 0.4218, TN 5,566, FP 314, FN 4, TP 116, cost PKR 62,817 versus
approve-everything PKR 3,633,297.

**Q: Why keep rules when model only was cheaper on test?**
Rules add scenario knowledge that the model may not learn from 600 fraud rows,
for example the velocity-burst and mule-receiver patterns, and they give clear
plain-English reasons. In the held-out test, combined model+rules caught 2 more
fraud rows than model only (116 versus 114) but flagged more legitimate rows (314
versus 161) and cost slightly more (PKR 62,817 versus PKR 60,397). On validation
the cost search still chose the combined thresholds, and the contract requires
rules combined with the model. We report the trade-off honestly rather than
claiming rules are always cheaper.

**Q: Why did you not use the four balance columns from PaySim?**
The dataset provider warns that detected fraud is cancelled, so post-transaction
balances leak the label. `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest` and
`newbalanceDest` are excluded from the modelling frame entirely; tests also
prove changing them does not change features. `isFlaggedFraud` is excluded from
features and reported only as an existing-rule baseline row. `nameOrig` and
`nameDest` are excluded as features; destination history is built causally from
earlier steps only.

**Q: Why is PaySim performance lower than Experiment A?**
PaySim has 0.1291% fraud (8,213 of 6,362,620) and we are not allowed to use the
leaky balance columns. Only eight allowed features and destination history are
available, so the test PR-AUC is 0.4985 with Random Forest at threshold 0.21918
(precision 0.6842, recall 0.4031). This is an honest benchmark result, not a
failure hidden by restoring excluded columns.

**Q: What is the biggest limitation?**
Synthetic data is easier than reality. The generator encodes five patterns, so
the Experiment A test PR-AUC of 0.8142 is optimistic for a real wallet. Also,
the required random split can put parts of one burst in different splits, which
can inflate performance. Future work should use time-based out-of-time
evaluation and real data with privacy safeguards. There is also a fairness
warning: new accounts had a 14.71% false-positive rate on test (5 of 34
legitimate new-account rows) versus 5.29% for established accounts.

**Q: Why does R09 never fire?**
On the generated data, the maximum new-receiver `amount_to_balance` is 0.8972,
just below the 0.9 threshold. We kept the frozen generator and rule unchanged,
tested R09 with unit tests including boundary cases, and reported the gap
honestly. R08 had 0 validation hits and 1 test hit.

**Q: How does `predict.py` get history for a new CSV?**
It loads the saved label-free history snapshot (30,000 rows) and merges new rows
in timestamp order, replacing a matching `transaction_id` snapshot row in place
to avoid double counting. It recomputes the same causal features with
`src/features.py`. For cold start (unseen customer/receiver), counts start from
the current row/zero and missing prior averages are imputed by the pipeline.

**Q: How does the dashboard avoid duplicated logic?**
Both dashboard tabs call `predict.score_transactions` after the same
`validate_prediction_frame` used by the CLI, so features, rules and decisions are
identical. `tests/test_dashboard.py` checks that dashboard decisions equal
`predict.predict_dataframe` on the sample CSV.

**Q: Why is there a blank PR-AUC for Rules only?**
Rules produce hard Review/Block/Approve decisions, not a ranked score, so a
precision-recall curve cannot be drawn. We leave PR-AUC blank and report
precision, recall, F1 and confusion counts. For Model + rules, PR-AUC is the
chosen model’s threshold-free ranking score while the other metrics use
Review/Block as positive.

**Q: How do you know it runs from a clean environment?**
Phase 8 installed the pinned `requirements.txt` into a fresh Python 3.12.16
environment with `uv` (127 packages) and ran every command in AGENTS section 10:
generator, train, decision, final test, predict, full PaySim benchmark, headless
Streamlit, ruff, pytest (106 passed) and notebook (62 cells, 0 errors, 14
figures). The 59 saved artifact SHA-256 hashes were unchanged. The plain
`python3.12 -m venv` + pip route is documented but was not completed in that
trial because of network interruptions.

**Q: Why did you add `pythonpath = ["."]` to `pyproject.toml`?**
During Phase 9 a direct `pytest -q` run from the active environment failed with
`ModuleNotFoundError: No module named 'src'` because the console script does not
add the project root to `sys.path`. Adding `pythonpath = ["."]` to the pytest
configuration makes the documented command work; all 106 tests then passed.

## 4. Five-minute demo script

Use the project root with `.venv` active. Keep a terminal and the report PDF or
browser tabs ready. Do not spend time retraining models during the demo; the
saved results and frozen artifacts are the evidence.

| Time | Action | What to say |
|---|---|---|
| 0:00-0:30 | Show the project tree and `reports/report.pdf` cover page. | “This is my individual mobile-wallet fraud project for DS-505, Scenario 1 with Level 2 option A. Experiment A uses my own seeded generator; Experiment B is the PaySim benchmark.” |
| 0:30-1:15 | Open `reports/results/eda_summary.json` or report Section 3. | “The dataset has 30,000 rows, 500 customers, 600 fraud rows (2.00%), five patterns of 120 each, 37.5% stealthy fraud and ~1% missing city/channel. The strongest single feature AUC is 0.9043, below 0.95.” |
| 1:15-2:00 | Show `reports/results/validation_results.csv` and `test_results.csv` or report Sections 5 and 7. | “I compared Dummy, a single ratio rule, Logistic Regression, Decision Tree, Random Forest and Isolation Forest, with and without balanced class weights. Random Forest without class weights had best validation PR-AUC 0.8798. I froze it and thresholds before test; test PR-AUC is 0.8142.” |
| 2:00-2:45 | Explain rules and cost trade-off using report Section 8 or `validation_decision_comparison.csv` and `test_decision_comparison.csv`. | “Rules R01-R09 and the model combine to Approve, Review or Block; rules only escalate. Thresholds 0.09 and 0.64 were chosen on validation by minimising PKR cost. On test the combined system catches 116 of 120 fraud rows at PKR 62,817 versus PKR 3,633,297 for approving everything; model only was PKR 60,397, and I report that trade-off.” |
| 2:45-3:30 | Run `python -m src.predict --input data/sample/new_transactions.csv --output decisions.csv` and show the first few rows with `head`. | “This is the CLI. It validates the CSV, uses the saved history snapshot, outputs decision, score, rules fired and reason in input order. The 300-row demo gives 269 Approve, 24 Review, 7 Block.” |
| 3:30-4:20 | Start Streamlit (`streamlit run src/dashboard.py`) or show already-open app. Upload `data/sample/transactions_sample.csv`, then show the single-transaction tab with the default and a suspicious row. | “Both tabs call the same scoring function as `predict.py`. Upload shows summary counts, table with reasons and flagged-by-hour/category charts; labels, if present, are stripped before scoring and used only for actual-fraud comparison. This suspicious form triggers R05, R06 and R08 and blocks with score 0.86.” |
| 4:20-4:45 | Show `docs/test_table.md` and run `pytest -q` if time allows (about 65 seconds; otherwise mention the saved output and row T65). | “There are 106 passing tests covering generator reproducibility, causality, leakage exclusion, every rule boundary, cost logic, `predict.py`, PaySim exclusions and dashboard behaviour. A clean environment reproduced all saved artifacts.” |
| 4:45-5:00 | Show report Section 11 ethics/fairness and limitations. | “The main limitation is synthetic data is easier than reality and the random split can mix bursts. New accounts had a 14.71% false-positive rate on test, so fairness must be monitored. R09 never fires on generated data; I kept and unit-tested it honestly.” |

## 5. Before the viva: student checklist

- Replace every `[SCREENSHOT: ...]` placeholder with a real screenshot from your
  own run (test output, `train --final`, `predict.py`, dashboard upload, single
  transaction and charts).
- Add the GitHub repository link and final code commit hash to `README.md` and
  the report cover, following the AGENTS section 14 process.
- Rehearse explaining the main code paths in `src/generator.py`,
  `src/features.py`, `src/rules.py`, `src/decision.py`, `src/predict.py` and
  `src/dashboard.py`; you should not present code you cannot explain.
- Be ready to show that test results were not tuned after freezing.
