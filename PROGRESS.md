# Progress

## Phase status

| Phase | Name | Status | Evidence |
|---|---|---|---|
| 0 | Setup | Done | `pytest -q` passes (4 tests), `ruff check .` passes, first commit made |
| 1 | Generator | Done | `pytest -q` passes (19 tests), `ruff check .` passes; 30,000 rows, 600 fraud (2.00%), 5 patterns x 120 rows; same seed gives identical CSV bytes |
| 2 | Features and EDA | Pending | |
| 3 | Models | Pending | |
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
