# DS-505 Fraud and Suspicious Transaction Detection

Individual Data Mining project (DS-505, MNS University of Agriculture, Multan).

- **Student:** Embeque
- **Roll number:** 4601 (confirmed by the student)
- **Scenario:** No. 1, Mobile wallet app
- **Level 2 option:** A, Streamlit dashboard

The project uses a seeded synthetic dataset for a mobile wallet app (Experiment A, the
main experiment), plus the public PaySim dataset as a benchmark (Experiment B).
PaySim is simulated data and is only used to validate the pipeline.

## Status

Phases 0-9 are complete (Phase 9 report remains a draft until the student adds
screenshots, the repository link and the final code commit hash):

- **Phase 0:** project setup, Python 3.12 environment and frozen requirements.
- **Phase 1:** seeded synthetic generator, data dictionary, sample data and tests.
- **Phase 2:** shared causal features, feature tests and the EDA notebook with
  captioned figures and saved results.
- **Phase 3:** preprocessing pipeline, stratified split, baselines, supervised
  models, Isolation Forest and the imbalance-handling validation study.
- **Phase 4:** business rules R01-R09, cost-based decision thresholds searched on
  validation, frozen Random Forest model and thresholds, and one held-out test
  evaluation with comparison table and plots.
- **Phase 5:** `src/predict.py` CLI and shared scoring function, input validation,
  label-free history snapshot saved with the model, cold-start handling and tests.
- **Phase 6:** PaySim benchmark (`src/benchmark.py`) repeating the pipeline on the
  public simulated dataset with leakage columns excluded, causal destination
  history, validation-only selection and held-out test results.
- **Phase 7:** Streamlit dashboard (`src/dashboard.py`, Level 2 option A) with
  CSV upload, single-transaction form, decision/score/reason display and flag
  charts by hour and category.
- **Phase 8:** verification — fresh Python 3.12 environment installed from
  `requirements.txt`, all commands re-run, 106 tests passing, 62-cell notebook
  executing cleanly and reproducible saved outputs.
- **Phase 9:** report draft and documentation — `reports/report.md` and
  27-page `reports/report.pdf` with every required section and 14 figures,
  `docs/ethics.md`, `docs/viva_notes.md`, and a fairness false-positive-rate
  script/table. The report stays marked draft until the student adds the
  repository link, final code hash and real screenshots.

Phase 10 will complete the acceptance audit and submission package.

## Environment

The project uses Python 3.12.

With `uv`:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Without `uv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On 30 December 2026 `requirements.txt` was installed into a fresh Python 3.12.16
environment with `uv`, and every command in this README was re-run successfully:
106 tests passed, `ruff check .` passed, the notebook executed with 0 errors and
the 59 saved model, result and figure files were byte-identical afterwards. The
details and real outputs are in `docs/test_table.md` (T65 and the
clean-environment verification section).

## Generate the synthetic dataset (Experiment A)

```bash
python -m src.generator
```

Defaults (seed 42, 500 customers, 30,000 transactions, 2% fraud, 90 days from
2026-01-01, PKR) are in `src/config.py`. This writes:

- `data/generated/transactions.csv` (full dataset, git-ignored),
- `data/sample/transactions_sample.csv` (300-row committed sample, random sample
  with seed 42, sorted chronologically),
- `data/sample/new_transactions.csv` (the same 300 rows without the label
  columns, used to demonstrate `predict.py`).

The column definitions, fraud patterns and realism checks are in
`docs/data_dictionary.md`.

## Exploratory data analysis

After generating the dataset, run the notebook top to bottom (it also runs with
`python -m jupyter nbconvert`):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_analysis.ipynb
```

The notebook imports feature logic from `src/features.py`, prints summary tables,
checks assertions (class balance, missing values, distributions, outliers and a
single-feature ROC-AUC leakage screen), saves seven captioned EDA figures to
`reports/figures/` plus EDA summary tables and `eda_summary.json` to
`reports/results/`, and reads the Phase 3 validation results. The committed notebook
already contains the executed outputs.

## Train and compare models (Experiment A validation study)

After generating the dataset, run:

```bash
python -m src.train
```

This builds the causal features (`src/pipeline.py`), splits the data 60/20/20
(stratified, seed 42), fits the preprocessing pipeline on the training split only,
and compares the DummyClassifier baseline, a single ratio threshold rule (threshold
chosen on training data), Logistic Regression, Decision Tree, Random Forest (with
`class_weight=None` and `"balanced"`, at the default 0.5 threshold and a tuned
threshold) and Isolation Forest on the validation split. Small hyperparameter grids
are searched with 3-fold `StratifiedKFold` on the training split. The test split is
not scored in this phase.

Outputs:

- `reports/results/validation_results.csv` (16 result rows with precision, recall,
  F1, PR-AUC, threshold and confusion counts),
- `reports/results/validation_hyperparameters.csv` (chosen parameters and CV
  PR-AUC),
- `reports/results/training_feature_auc_screen.csv` (single-feature AUC screen on
  the training split),
- `reports/results/validation_metadata.json` (split counts, thresholds and warning
  flags),
- `reports/figures/validation_precision_recall_curves.png`.

## Business rules, decisions and held-out test (Experiment A, Phase 4)

After generating the data (and running `python -m src.train` if the Phase 3
validation files in `reports/results/` are not present), run:

```bash
python -m src.decision
python -m src.train --final
```

- `python -m src.decision` searches `t_review < t_block` over 0.00-1.00 in steps
  of 0.01 on the **validation split only**, minimising total cost with the
  assumptions in `src/config.py`: missed fraud costs the transaction amount,
  fraud or legitimate Review costs PKR 100, missed/approved legitimate costs 0
  and a blocked legitimate transaction costs PKR 500. Ties prefer fewer flagged
  rows, then lower thresholds.
- It freezes the chosen Random Forest (`class_weight=None`, `max_depth=None`,
  `n_estimators=100` from validation cross-validation) and thresholds
  **`t_review = 0.09`, `t_block = 0.64`** in `models/random_forest_pipeline.joblib`
  and `models/thresholds.json`. The **test split is not scored** by this command.
- `python -m src.train --final` loads those frozen artifacts, scores the held-out
  test split (6,000 rows, 120 fraud) once, and never tunes on test.
- Rules R01-R09 are pure functions in `src/rules.py`; final decisions are
  Approve / Review / Block, with rules able to only escalate the model decision.
  The rules table, cost table, validation sensitivity and test results are in
  `docs/rules.md`. The test evidence table is in `docs/test_table.md`.

Outputs:

- `models/random_forest_pipeline.joblib` and `models/thresholds.json` (frozen
  before test);
- `reports/results/validation_decision_comparison.csv`,
  `review_cost_sensitivity.csv`, `validation_rule_hit_counts.csv`;
- `reports/results/test_results.csv` (18 rows, held-out test: baselines, all
  model/class-weight configurations, Rules only and Model + rules),
  `test_decision_comparison.csv`, `test_metadata.json`, `test_rule_hit_counts.csv`;
- `reports/figures/validation_cost_vs_threshold.png`,
  `test_precision_recall_curve.png`, `test_confusion_matrices.png`.

## Score new transactions (`predict.py`, Phase 5)

After freezing the model with `python -m src.decision`, score a CSV of new raw
transactions (without `is_fraud` or `fraud_pattern`):

```bash
python -m src.predict --input data/sample/new_transactions.csv --output decisions.csv
```

What it does:

- Validates the input schema and types and fails with a clear `Error:` message for
  missing/unexpected columns, label columns, duplicate `transaction_id`, bad
  timestamps, non-numeric amounts/counts, non-boolean flags or unknown category
  values. Missing `city`/`channel` are allowed because the training data has them.
- Loads the frozen model (`models/random_forest_pipeline.joblib`), frozen
  thresholds (`models/thresholds.json`, `t_review=0.09`, `t_block=0.64`) and the
  label-free history snapshot saved with the model
  (`models/history_snapshot.csv`: `transaction_id`, `timestamp`, `customer_id`,
  `receiver_id`, `txn_type`, `amount`, `balance_before` only; no labels).
- Merges the snapshot with the new rows in timestamp order, computes the same
  causal history features in `src/features.py` and `src/pipeline.py`, applies the
  shared rules in `src/rules.py` and combines model and rule decisions in
  `src/decision.py`. If an input `transaction_id` already exists in the snapshot
  (for example when re-scoring known rows), its snapshot row is replaced in place
  so history is not double-counted.
- Cold start: a new customer or receiver with no prior snapshot rows still gets a
  valid score and decision. Trailing counts start from zero/current row, missing
  prior-average features are imputed by the model pipeline, and rules that need
  them do not fire.
- Writes `transaction_id, fraud_score, decision, rules_fired, reason` in the
  original input order. Every row, including Approved rows, has a plain-English
  reason giving the model score against both thresholds and every fired rule ID
  with its text and action.
- The reusable function `src.predict.predict_dataframe` (and `score_transactions`)
  is the single scoring path that the dashboard also calls, so feature, rule and
  decision logic is never duplicated.

The 300-row demo input `data/sample/new_transactions.csv` produces 269 Approve,
24 Review and 7 Block decisions, with 25 rows firing at least one rule.

## Run the PaySim benchmark (Experiment B, Phase 6)

PaySim is a public simulated mobile-money dataset (CC BY-SA 4.0, Kaggle
`ealaxi/paysim1`, cited as E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim:
A financial mobile money simulator for fraud detection", EMSS 2016). It is used
only as a benchmark and never replaces the synthetic Experiment A dataset. The
full file is expected at `data/raw/paysim.csv` (ignored by Git; path configurable
with `--input`). A small 10,000-row committed sample is at
`data/sample/paysim_sample.csv` for inspection and the notebook's "demo only"
fallback.

With the full PaySim CSV in place, run:

```bash
python -m src.benchmark --input data/raw/paysim.csv
```

Optional `--sample-size` changes the seeded stratified sample size (default
1,000,000 rows). The command:

- validates the 11-column PaySim schema with explicit dtypes and reports the
  verified row count, fraud count/rate, `isFlaggedFraud` counts and how often
  `nameOrig` repeats;
- never loads the four balance columns (`oldbalanceOrg`, `newbalanceOrig`,
  `oldbalanceDest`, `newbalanceDest`) into the working frame and never uses
  `isFlaggedFraud`, `nameOrig` or `nameDest` as model features;
- builds causal destination history on the full file before sampling: `type`,
  `amount`, `log_amount`, `hour = step % 24` (stated assumption),
  `dest_is_merchant`, `dest_prior_txn_count`, `dest_prior_amount_sum` and
  `amount_to_dest_prior_mean`, using only strictly earlier steps;
- draws a seeded stratified sample, splits 60/20/20 (stratified, seed 42),
  fits the DummyClassifier, single amount rule (threshold chosen on training),
  Logistic Regression, Decision Tree, Random Forest (`class_weight=None` and
  `"balanced"`), Isolation Forest, and reports `isFlaggedFraud` as an existing
  rule baseline row;
- selects the benchmark configuration and threshold on validation only, writes
  the frozen selection to `models/paysim_thresholds.json`, then scores the test
  split once. Business rules and cost assumptions are not applied to PaySim.

Outputs: `reports/results/benchmark_dataset_summary.json`,
`benchmark_validation_results.csv`, `benchmark_validation_hyperparameters.csv`,
`benchmark_validation_metadata.json`, `benchmark_test_results.csv`,
`benchmark_test_metadata.json`, `models/paysim_thresholds.json`, and figures
`benchmark_validation_precision_recall_curves.png`,
`benchmark_test_precision_recall_curve.png`,
`benchmark_test_confusion_matrix.png`.

On the full PaySim file the run verified 6,362,620 rows and 8,213 fraud rows
(0.1291%). The validation study selected Random Forest (`class_weight=None`,
`max_depth=8`, `n_estimators=100`) with validation PR-AUC 0.4870 and frozen
threshold 0.21918; on the 200,000-row test split (258 fraud) it achieved PR-AUC
0.4985, precision 0.6842, recall 0.4031 and F1 0.5073. Scores are much lower
than Experiment A, which is the honest benchmark result without the excluded
balance columns.

The notebook checks whether `data/raw/paysim.csv` exists: if it is absent, the
benchmark cells run a clearly labelled "demo only" analysis on the committed
sample while still showing the saved full-run results.

## Run the dashboard (Level 2, option A, Phase 7)

With the virtual environment active (or using `.venv/bin/python -m streamlit`):

```bash
streamlit run src/dashboard.py
```

The dashboard has two tabs, and both call the same shared scoring function as
`src/predict.py` (`predict.score_transactions`):

- **Upload CSV:** uploads a CSV with the 15 raw transaction columns (without
  labels) and shows decision counts, a table with score, decision, fired rules
  and reason for every row, and bar charts of flagged transactions (Review or
  Block) by hour and by transaction type. Optional `is_fraud`/`fraud_pattern`
  columns are allowed: labels are used only to show actual fraud beside flagged
  counts in the table and charts and are removed before scoring. Try
  `data/sample/new_transactions.csv` or `data/sample/transactions_sample.csv`.
- **Single transaction:** a form for the 15 raw columns shows the decision,
  fraud score, fired rules and plain-English reason. New customers or receivers
  use the documented cold-start behaviour.

Bad input (missing columns, wrong types, unknown categories, invalid labels,
empty or malformed CSV) shows a friendly error message instead of crashing.
`reports/results/dashboard_demo.json` records the real demo results on the
committed 300-row sample: 269 Approve, 24 Review, 7 Block, 25 rows with a rule,
31 flagged rows and 9 actual fraud rows; the default single transaction scores
0.010000 (Approve) and a suspicious new-device/new-receiver/new-account
transaction triggers R05, R06 and R08 and blocks. The Streamlit app is tested
headlessly with `AppTest` in `tests/test_dashboard.py` (upload with and without
labels, single-transaction form, bad input and charts).

## Report and fairness table

The report source is `reports/report.md`; the PDF is `reports/report.pdf`.
Build it with pandoc and typst (both already installed on the development
machine):

```bash
pandoc reports/report.md -o reports/report.pdf --pdf-engine=typst
```

Every number in the report comes from `reports/results/` or a real command
output. The cover and Section 10 still contain explicit student placeholders
for real screenshots, the GitHub repository link and the final code commit hash,
so the report is a draft and is not marked final yet.

`scripts/fairness_fpr.py` computes the held-out false-positive rate table
`reports/results/test_fairness_fpr.csv` by city, channel and account age from
the frozen model and thresholds. Ethics, limitations and the full table are in
`docs/ethics.md`; viva preparation notes and a 5-minute demo script are in
`docs/viva_notes.md`.

## Checks

```bash
pytest -q
ruff check .
jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_analysis.ipynb
```

The committed notebook contains executed sections through the PaySim benchmark
and the Level 2 dashboard helper results (0 errors).
