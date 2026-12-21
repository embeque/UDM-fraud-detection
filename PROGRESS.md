# Progress

## Phase status

| Phase | Name | Status | Evidence |
|---|---|---|---|
| 0 | Setup | Done | `pytest -q` passes (4 tests), `ruff check .` passes, first commit made |
| 1 | Generator | Done | `pytest -q` passes (19 tests), `ruff check .` passes; 30,000 rows, 600 fraud (2.00%), 5 patterns x 120 rows; same seed gives identical CSV bytes |
| 2 | Features and EDA | Done | `pytest -q` passes (28 tests), `ruff check .` passes; `nbconvert` executes the notebook with no errors; 7 captioned figures (`reports/figures/`) and 14 result files (`reports/results/`); assertions pass |
| 3 | Models | Done | `pytest -q` passes (46 tests), `ruff check .` passes; `python -m src.train` writes `reports/results/validation_results.csv` (16 rows), hyperparameters, training single-feature AUC screen (max 0.9043, below 0.95) and validation PR curves; validation PR-AUC max 0.8798, no near-perfect warning; notebook runs with 0 errors and 8 embedded figures |
| 4 | Rules, decisions and cost | Pending | |
| 5 | predict.py | Pending | |
| 6 | PaySim benchmark | Pending | |
| 7 | Dashboard | Pending | |
| 8 | Verification | Pending | |
| 9 | Report | Pending | |
| 10 | Audit and submission | Pending | |

## Phase 0: Setup

### Done
- Inspected the folder: only `AGENTS.md` and the PaySim CSV were present.
- Verified the PaySim CSV: 6,362,620 data rows (6,362,621 lines including the header)
  and the header matches the specification:
  `step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud`.
- Moved the PaySim CSV to `data/raw/paysim.csv` (git-ignored, 471 MB).
- Created a Python 3.12 virtual environment at `.venv` with `uv` and installed the
  core libraries. `requirements.txt` contains the exact frozen versions.
- Created the folder skeleton, `.gitignore`, `pyproject.toml`, `src/__init__.py`,
  `src/config.py`, `tests/test_setup.py`, `README.md` and `docs/ai_usage.md`.
- Initialised the Git repository and made the first commit.

### Environment (verified output)

```text
Python 3.12.16
pandas 3.1.2
numpy 2.5.5
scikit-learn 1.10.0
streamlit 1.68.0
matplotlib 3.11.2
```

```text
$ .venv/bin/python -m pytest -q
....                                                                     [100%]

$ .venv/bin/ruff check .
All checks passed!
```

### Decisions
- Used `uv venv --python 3.12` because the system Python is 3.14 and the project
  requires Python 3.12 (R1). A `python3.12 -m venv` route for the instructor is in
  the README.
- Kept the raw PaySim file out of Git by placing it in `data/raw/`, which is ignored.
- `requirements.txt` is the full frozen environment so the instructor can reproduce
  exact versions.

### Problems faced
- `python3.12` was not on the PATH. `uv` had a managed Python 3.12.16, so no system
  package installation was needed.
- `typst` is not installed on the system. It is only needed to build the report PDF
  in Phase 9; installing it will require `sudo` and will be asked about then.

### Open issues / waiting on student
- Roll number `4601` was confirmed by the student in Phase 1.
- GitHub repository link (not needed until the README/report are finalised).
- Instructor approval of the PaySim dataset and confirmation of Scenario 1 /
  Level 2 option A are student responsibilities.

## Phase 1: Generator

### Done
- Added Experiment A defaults to `src/config.py`: seed 42, 500 customers, 30,000
  transactions, 2% target fraud rate, 90 days from 2026-01-01, PKR, categories and
  fraud pattern names.
- Wrote `src/generator.py`, a seeded generator using one
  `numpy.random.Generator` passed explicitly to every helper.
  - 30,000 transactions, 500 customers, 90-day window.
  - 600 fraud rows (2.00%), exactly 120 rows for each of the 5 patterns.
  - Realistic legitimate activity, five suspicious-legitimate stories, about 1%
    missing `city` and `channel` independent of the label, warm-up known devices
    and receivers, internally consistent non-negative balances.
  - Single-row `new_device_takeover` episodes are placed last for each customer,
    with an end-of-history reserve, so balances stay realistic.
- Wrote `docs/data_dictionary.md` with every raw column, every engineered feature,
  all five fraud patterns, realism definitions and the synthetic-data licence note.
- Generated the full dataset (git-ignored) and the committed 300-row sample
  (`data/sample/transactions_sample.csv`, `data/sample/README.md`).
- Added `tests/test_generator.py` (15 generator tests) covering size, types,
  fraud rate, pattern shapes, stealth fraud, suspicious legitimate activity,
  missingness, balance consistency, warm-up/new-flag semantics, raw-feature
  ROC-AUC check, reproducibility and sample output.

### Verified output

```text
$ .venv/bin/python -m src.generator
Wrote 30,000 transactions (600 fraud, 2.00%) to .../data/generated/transactions.csv
Wrote sample of 300 rows to .../data/sample/transactions_sample.csv

$ .venv/bin/python -m pytest -q
...................                                                      [100%]

$ .venv/bin/ruff check .
All checks passed!
```

Key measured facts from the generated data:

- Fraud rows: 600 (2.00%); each pattern has 120 rows.
- Stealthy fraud: 225 rows (37.5% of fraud), above the 20% requirement.
- Suspicious legitimate union (new device OR night transfer >= PKR 20,000 OR >3x
  customer legit mean): 1,179 rows (4.01% of legitimate rows), above 3%; all five
  planted stories are present.
- Missing values: 287 city (0.96%) and 319 channel (1.06%).
- Raw feature ROC-AUC check: no raw column or category indicator exceeds 0.95
  (highest raw single signal is the transfer indicator at about 0.82).
- Balance consistency: 0 bad transitions, 0 negative balances.

### Decisions
- Fraud counts are allocated exactly evenly across the five patterns (120 each).
- `velocity_burst` episodes use distinct customers so each burst is 5-10 transfers
  within at most 9 minutes (inside the 10-minute rule).
- `mule_receiver` episodes use 10-18 distinct senders within at most 10 hours,
  daytime, known device and modest amount, so they are both mule fraud and
  stealthy fraud.
- `new_device_takeover` episodes are generated after all other events, one per
  chosen customer, at that customer's last transaction. This keeps balances
  non-negative without inflating initial balances.
- Amount spikes are adjusted to exceed 3.2x both the customer's mean legitimate
  amount and their causal prior average, with a margin over the 3x definition.
- The committed sample is a random 300-row sample with seed 42, sorted by timestamp.

### Problems faced
- The first balance simulation produced huge balances (up to about PKR 11 million)
  and huge takeover amounts. A takeover early in a customer's history drained most
  of the balance, so the loop kept raising the initial balance to pay later
  transactions. Fixed by making takeover the customer's final transaction for a
  unique customer and adding a realistic end-of-history reserve.
- Some amount-spike rows were only 1.67x the customer's mean legitimate amount when
  that customer also had other large payments. Fixed by adding
  `_enforce_amount_spikes`, which raises each spike above 3.2x both the legit mean
  and the causal prior average.
- The first version of the new-flag test assumed the first row in the CSV is the
  first use of a device. That failed because warm-up history intentionally makes
  some first rows known. The test now checks that a repeated use is never marked
  new and that first observed uses may be False only because of warm-up history.

### Next
Phase 2: `src/features.py` (the 12 causal engineered features), causality and
leakage tests, and EDA with 4+ captioned plots, class balance, distributions,
missing values and outlier checks with `assert` statements.

## Phase 2: Features and EDA

### Done
- Wrote `src/features.py` with the 12 shared engineered features:
  - time features: `hour`, `day_of_week`, `is_weekend`, `is_night`;
  - history features: `txn_count_10min`, `txn_count_1h`, `amount_sum_1h`,
    `seconds_since_prev_txn`, `cust_avg_amount_prior`, `amount_to_cust_avg`,
    `amount_to_balance`, `distinct_senders_to_receiver_24h`.
  - `TimeFeatureTransformer` is a stateless custom scikit-learn transformer for the
    time features so they can live inside the modelling `Pipeline`.
  - History features are computed on time-sorted rows using only the current row
    and earlier rows, never labels or identifiers, and are returned aligned to the
    original input order.
  - With fewer than 5 prior transactions, `cust_avg_amount_prior` and
    `amount_to_cust_avg` are missing.
- Wrote `tests/test_features.py` (9 tests) covering time feature values, the custom
  transformer in a `Pipeline`, exact hand-checked window counts/sums/lags, inclusive
  window boundaries, row-order alignment after shuffling, causality when future rows
  are appended, label/identifier exclusion, missing-value counts, invariants and the
  single-feature ROC-AUC screen on generated data.
- Moved the shared generated-data pytest fixture to `tests/conftest.py`.
- Created and executed `notebooks/fraud_analysis.ipynb` with the full EDA section
  (15 code cells, 7 captioned plots, `assert` statements throughout).
  - Figures saved as PNG in `reports/figures/`.
  - EDA tables and summary metrics saved in `reports/results/` (14 files) so report
    numbers are traceable to code output.

### Verified output

```text
$ .venv/bin/python -m pytest -q
............................                                             [100%]

$ .venv/bin/ruff check .
All checks passed!

$ .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_analysis.ipynb
[NbConvertApp] Converting notebook notebooks/fraud_analysis.ipynb to notebook
[NbConvertApp] Writing 372351 bytes to notebooks/fraud_analysis.ipynb
```

Notebook run check from saved outputs: `errors: []`, `images: 7`, captions
`Figure 1` to `Figure 7`.

Key measured EDA facts (from `reports/results/eda_summary.json` and tables):

- Rows 30,000; customers 500; fraud 600 (2.00%); imbalance ratio 49:1.
- Missing values: `city` 287 rows (0.96%), `channel` 319 rows (1.06%); no other
  missing values. `P(missing | fraud)` = 1.67% city / 1.17% channel;
  `P(missing | legitimate)` = 0.94% city / 1.06% channel.
- `amount` range PKR 100 to 147,085, skewness 8.13; medians PKR 2,241.50
  (legitimate) and PKR 12,170 (fraud).
- IQR outliers: `amount` 2,240 rows (7.47%, fraud rate 15.45% among them);
  `balance_before` 996 rows (3.32%); `account_age_days` 0; `failed_pin_attempts`
  3,218 rows (10.73%).
- Fraud rate by time: 10.61% at night (00:00-05:59) versus 1.58% daytime; peak
  15.35% at 01:00. Transfers carry 565 of 600 fraud rows (5.85% fraud rate);
  cash-out has 35 fraud rows (0.68%).
- Fraud patterns: 120 rows each; median amounts PKR 13,587 (amount_spike),
  2,111 (mule_receiver), 23,486.50 (new_device_takeover), 79,452
  (night_large_transfer), 2,291.50 (velocity_burst).
- Realism: 225 stealthy fraud rows (37.5% of fraud); 1,179 suspicious legitimate
  rows (4.01% of legitimate).
- Single-feature AUC screen: highest engineered feature `amount_sum_1h` 0.906,
  then `txn_count_10min` 0.841 and `txn_count_1h` 0.837; highest raw feature
  `txn_type=transfer` 0.816, then `is_new_receiver` 0.784 and `amount` 0.777. All
  are below the 0.95 warning level.

### Decisions
- Trailing windows are inclusive: transfers at exactly current time minus 600 s,
  3,600 s, or 86,400 s are still counted. Ties on the exact same timestamp use input
  order, which will be documented for `predict.py`.
- `distinct_senders_to_receiver_24h` counts distinct customers across all
  transaction types for that receiver in the trailing 24 hours. Rule R07 later adds
  the `transfer` condition.
- History features are computed for all rows before splitting (label-free and
  past-only), as required. The single-feature AUC screen in the EDA notebook uses
  all generated rows as an initial check; the formal training-split check will be
  added in the Phase 3 pipeline before fitting models.
- EDA figures are saved with explicit captions and EDA numbers are written to
  `reports/results/`, not typed by hand, so the final report can cite them.
- `TimeFeatureTransformer` output is a small DataFrame and can be placed inside a
  `Pipeline`/`ColumnTransformer` in Phase 3.

### Problems faced
- Pandas 4 emitted a deprecation warning for `Series.dt.dayofweek`; changed to
  `Series.dt.day_of_week`.
- The first draft of the notebook text guessed that `distinct_senders_to_receiver_24h`
  was the strongest engineered feature (about 0.71). The real notebook output showed
  `amount_sum_1h` at 0.906 because large fraud transfers raise the trailing one-hour
  sum. Corrected the notebook caption and summary to the measured values; the 0.95
  leakage screen still passes.
- `ruff check .` also lints notebook cells: it flagged imports after the path setup
  (`E402`) and one long assertion line (`E501`). Added `# noqa: E402` to the three
  local imports and split the long assertion into a variable.
- A shell command wrapper used `status=...`, which is a read-only variable in zsh;
  reran the command normally. No code change was needed.

### Open issues / waiting on student
- Roll number 4601 confirmed; GitHub repository link still to be provided later.
- Instructor approval of PaySim and confirmation of Scenario 1 / Level 2 option A
  remain student responsibilities.
- `typst` for the PDF report is still not installed; will ask before installing in
  Phase 9.

### Next
Phase 3: preprocessing pipeline (`src/pipeline.py`) with `ColumnTransformer`,
imputers/encoders/scaler fitted on training data only, stratified 60/20/20 split
(seed 42), baseline majority classifier and single threshold rule, Logistic
Regression, Decision Tree, Random Forest and Isolation Forest, imbalance study
(`class_weight=None` versus `"balanced"`, default 0.5 versus tuned threshold),
small `StratifiedKFold` hyperparameter search on training data, validation results
table saved in `reports/results/`, and training-split single-feature AUC check.

## Phase 3: Models

### Done
- Added modelling defaults to `src/config.py`: 60/20/20 split fractions, 3-fold
  `StratifiedKFold` with average-precision scoring, default 0.5 threshold, 0.95
  single-feature AUC limit, 0.98 PR-AUC warning level, ratio baseline feature
  (`amount_to_balance`), small grids for Logistic Regression, Decision Tree and
  Random Forest, class-weight options and fixed Isolation Forest settings.
- Wrote `src/pipeline.py`:
  - `build_model_frame` computes the causal history features on the time-sorted
    data before splitting (label-free and past-only) and prepares numeric/categorical
    columns.
  - `split_model_frame` makes a reproducible stratified 60/20/20 train/validation/
    test split with seed 42.
  - `make_preprocessor` builds a `ColumnTransformer` with the custom
    `TimeFeatureTransformer`, median imputation + `StandardScaler` for numeric
    features and most-frequent imputation + `OneHotEncoder` for categoricals.
  - `split_features_target` excludes identifiers, labels (`is_fraud`,
    `fraud_pattern`) and the raw timestamp from the model input matrix.
  - Factories create the majority `DummyClassifier`, supervised estimators with
    `class_weight=None` or `"balanced"`, and the label-free `IsolationForest`
    pipeline.
- Wrote `src/evaluate.py`: score extraction (fraud probability for classifiers,
  `-score_samples` for Isolation Forest), fraud-class precision/recall/F1/PR-AUC and
  confusion counts, F1 threshold tuning, standard result rows and PR-curve points.
- Wrote `src/train.py` (run with `python -m src.train`):
  - Loads the generated CSV with type checks.
  - Screens every raw and engineered feature on the training split only and asserts
    that no single feature has ROC-AUC above 0.95.
  - Fits the DummyClassifier baseline, the single ratio rule baseline (threshold
    chosen on training data) and each supervised model with both class-weight
    settings, searching each small grid with `StratifiedKFold` on training data and
    scoring validation data at the default 0.5 and F1-tuned validation thresholds.
  - Fits Isolation Forest without labels and tunes only its threshold on validation.
  - Saves validation result tables and hyperparameters in `reports/results/`,
    validation precision-recall curves in `reports/figures/`, and metadata
    including split sizes and warning flags.
- Updated `TimeFeatureTransformer` to output float columns so the preprocessed
  matrix is numeric, and updated its unit test accordingly.
- Appended a Phase 3 validation-study section to `notebooks/fraud_analysis.ipynb`
  (reads saved validation output files, displays tables and the PR-curve figure,
  with assertions) and re-executed the notebook.
- Added `tests/test_evaluate.py`, `tests/test_pipeline.py` and `tests/test_train.py`
  covering metrics, threshold tuning, split stratification/reproducibility, feature
  exclusion, training-only imputation, estimator grids, Isolation Forest score
  extraction, feature AUC screen and the ratio rule baseline.

### Verified output

```text
$ .venv/bin/python -m src.train
Loaded 30,000 raw rows from data/generated/transactions.csv
Split (stratified, seed 42): train=18,000, validation=6,000, test=6,000 (test held out)
Training single-feature AUC screen: max 0.9043 (amount_sum_1h), below 0.95
Single ratio rule threshold chosen on training: 0.321796
Validation results (thresholds and scores chosen on validation only):
                                model imbalance_method  threshold  precision  recall     f1  pr_auc
           DummyClassifier (majority)   not_applicable   0.500000     0.0000  0.0000 0.0000  0.0200
Single ratio rule (amount_to_balance)   not_applicable   0.321796     0.5652  0.4333 0.4906  0.4293
                  Logistic Regression             none   0.500000     0.7701  0.5583 0.6473  0.7217
                  Logistic Regression             none   0.276184     0.6715  0.7667 0.7160  0.7217
                  Logistic Regression         balanced   0.500000     0.3979  0.9583 0.5623  0.6725
                  Logistic Regression         balanced   0.982221     0.6296  0.7083 0.6667  0.6725
                        Decision Tree             none   0.500000     0.7308  0.6333 0.6786  0.7869
                        Decision Tree             none   0.454545     0.7265  0.7083 0.7173  0.7869
                        Decision Tree         balanced   0.500000     0.4721  0.9167 0.6232  0.7332
                        Decision Tree         balanced   0.930380     0.6478  0.8583 0.7384  0.7332
                        Random Forest             none   0.500000     0.8469  0.6917 0.7615  0.8798
                        Random Forest             none   0.400000     0.8033  0.8167 0.8099  0.8798
                        Random Forest         balanced   0.500000     0.7133  0.8500 0.7757  0.8754
                        Random Forest         balanced   0.555000     0.7833  0.7833 0.7833  0.8754
                     Isolation Forest   not_applicable   0.500000     0.2174  0.5417 0.3103  0.3577
                     Isolation Forest   not_applicable   0.546608     0.6049  0.4083 0.4876  0.3577
Wrote .../reports/results/validation_results.csv (16 rows)
```

```text
$ .venv/bin/python -m pytest -q
..............................................                           [100%]

$ .venv/bin/ruff check .
All checks passed!

$ .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_analysis.ipynb
[NbConvertApp] Converting notebook notebooks/fraud_analysis.ipynb to notebook
[NbConvertApp] Writing 593113 bytes to notebooks/fraud_analysis.ipynb
```

Notebook check from saved outputs: 39 cells, `errors: []`, 8 embedded images
(7 EDA figures + Figure 8 for validation PR curves).

Key measured Phase 3 facts (from saved files in `reports/results/`):

- Split: 18,000 train (360 fraud), 6,000 validation (120 fraud), 6,000 test
  (120 fraud, not scored).
- Training-split single-feature AUC screen: maximum 0.9043 for `amount_sum_1h`;
  next `txn_count_10min` 0.8433, `txn_count_1h` 0.8389, `txn_type=transfer` 0.8178.
  All below 0.95.
- Validation PR-AUC: Random Forest none 0.8798 (best), Random Forest balanced
  0.8754, Decision Tree none 0.7869, Decision Tree balanced 0.7332, Logistic
  Regression none 0.7217, Logistic Regression balanced 0.6725, single ratio rule
  0.4293, Isolation Forest 0.3577, Dummy 0.0200. Maximum is below the 0.98
  near-perfect warning level (`near_perfect_warning: false`).
- Class weights at default 0.5: balanced weights raise recall (e.g. Logistic
  Regression 0.558 -> 0.958) but lower precision (0.770 -> 0.398) and F1 at 0.5
  (0.647 -> 0.562); PR-AUC is threshold-free and slightly lower with balanced
  weights for all three supervised models.
- Tuning the threshold raises F1 for every supervised model; examples: Random
  Forest none 0.7615 -> 0.8099 (threshold 0.400), Decision Tree balanced
  0.6232 -> 0.7384 (threshold 0.930380), Logistic Regression none 0.6473 ->
  0.7160 (threshold 0.276184).
- Ratio rule baseline: threshold 0.321796 chosen on training; validation precision
  0.5652, recall 0.4333, F1 0.4906, PR-AUC 0.4293.

### Decisions
- Logistic Regression grid uses scikit-learn 1.10's `alpha` parameter instead of
  the deprecated `C` (logistic regression still solves the same L2 problem). The
  grid is `alpha` in `[0.1, 1.0, 10.0, 100.0]`.
- Single-feature leakage screen runs on the training split only in
  `src/train.py` (as required) and is saved to
  `reports/results/training_feature_auc_screen.csv`.
- Isolation Forest is fitted with features only (no labels); its score is
  `-score_samples`; its validation threshold is tuned by F1 for this study, and
  its fixed settings are not tuned using labels.
- Thresholds in the Phase 3 validation table are study thresholds chosen on
  validation. They are not final deployment thresholds; Phase 4 adds business rules
  and cost-based decisions and freezes the final model and thresholds before
  scoring the test split.
- The test split exists and is kept untouched in Phase 3; no test metrics were
  produced.

### Problems faced
- First version of `TimeFeatureTransformer.transform` returned integer/boolean
  columns, which made the `ColumnTransformer` output dtype `object` and caused a
  `numpy.isnan` dtype error during checking. Fixed by casting the time features to
  float in the transformer and updating the unit test to expect float output.
- scikit-learn 1.10 emitted `FutureWarning` messages during the first training run
  because the Logistic Regression `C` parameter is deprecated. Switched the grid
  to `alpha` (equivalent to `1/C`), confirmed no warnings, and re-ran the study.
- One hand-written expected value in `tests/test_evaluate.py` was wrong (it expected
  a false positive at threshold 0.25 when the score 0.2 was below the threshold).
  Corrected the test input threshold to 0.15 so the example genuinely has one row
  in each confusion-cell, and re-ran the tests.

### Open issues / waiting on student
- Roll number 4601 confirmed; GitHub repository link still to be provided later.
- Instructor approval of PaySim and confirmation of Scenario 1 / Level 2 option A
  remain student responsibilities.
- `typst` for the PDF report is still not installed; will ask before installing in
  Phase 9.

### Next
Phase 4: business rules R01-R09 as pure functions with reasons, rules table,
decision logic combining model score and rules into Approve / Review / Block,
cost table and threshold grid search on validation, sensitivity analysis, frozen
thresholds and model, final test-set evaluation table (including rules only and
model + rules rows), and required plots.
