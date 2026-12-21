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

Phases 0-4 are complete:

- **Phase 0:** project setup, Python 3.12 environment and frozen requirements.
- **Phase 1:** seeded synthetic generator, data dictionary, sample data and tests.
- **Phase 2:** shared causal features, feature tests and the EDA notebook with
  captioned figures and saved results.
- **Phase 3:** preprocessing pipeline, stratified split, baselines, supervised
  models, Isolation Forest and the imbalance-handling validation study.
- **Phase 4:** business rules R01-R09, cost-based decision thresholds searched on
  validation, frozen Random Forest model and thresholds, and one held-out test
  evaluation with comparison table and plots.

Later phases will add `predict.py`, the PaySim benchmark, the dashboard and the
report.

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

## Generate the synthetic dataset (Experiment A)

```bash
python -m src.generator
```

Defaults (seed 42, 500 customers, 30,000 transactions, 2% fraud, 90 days from
2026-01-01, PKR) are in `src/config.py`. This writes:

- `data/generated/transactions.csv` (full dataset, git-ignored),
- `data/sample/transactions_sample.csv` (300-row committed sample, random sample
  with seed 42, sorted chronologically).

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

## Checks

```bash
pytest -q
ruff check .
jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_analysis.ipynb
```

The committed notebook contains executed EDA and Phase 3/4 sections (0 errors).
Run instructions for `predict.py` and the dashboard will be added as those
components are built.
