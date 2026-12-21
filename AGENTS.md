# AGENTS.md: DS-505 Fraud and Suspicious Transaction Detection

You cannot see the course brief. This file is the complete specification. Read all of it
before doing anything, and re-read it plus `PROGRESS.md` at the start of every session.
If anything here conflicts with a later idea of yours, this file wins. If it conflicts
with an explicit instruction from the student, point out the conflict and ask.

## 1. Project facts

| Item | Value |
|---|---|
| Student | Embeque |
| Roll number | `4601` (ask if still unfilled; never invent it) |
| Course | DS-505 Data Mining, MNS University of Agriculture, Multan |
| Repository name | `DS-505-project-<ROLL_NO>` |
| Scenario | No. 1: Mobile wallet app |
| Level 2 option | A: Streamlit dashboard (only this one) |
| Developer OS | Arch Linux (Omarchy) |
| Project type | Individual. The student must explain every line in a viva |

## 2. Mission

Build a fraud detection system in Python for a mobile wallet app. Generate a seeded
synthetic transaction dataset with realistic fraud, train anomaly-detection and
classification models, combine model scores with business rules into
**Approve / Review / Block**, and report with metrics suited to imbalanced data.

There are **two experiments**. Do not confuse them:

- **Experiment A (main):** data produced by *our own generator*. Everything applies here:
  EDA, models, rules, decisions, cost, `predict.py`, dashboard.
- **Experiment B (benchmark):** the public PaySim CSV the student downloaded. It repeats
  the same ML pipeline to validate the approach. **It never replaces the generator.**

Learning outcomes the work must demonstrate: schema design and reproducible data,
leakage-free preprocessing with imbalance handling, model comparison against a baseline,
precision/recall/F1/PR-AUC and cost-based thresholds, rules plus model decisions
justified to stakeholders, and testing and reproducibility with Git and pytest.

## 3. Requirements (the contract)

Audit against these IDs at the end.

### Rules
- **R1** Python 3.12 with pandas and scikit-learn. imbalanced-learn is optional. No
  XGBoost, LightGBM, CatBoost or deep learning.
- **R2** PEP 8, docstrings, meaningful names, no hard-coded file paths.
- **R3** One Git repository, committed often, at least 10 meaningful commits.
- **R4** Fixed random seeds. The notebook runs top to bottom (Restart and Run All).
- **R5** No real customer, bank or card data. Public data must have a clear licence and be cited.
- **R6** Any generative-AI use is declared in the report: tool, purpose, prompts.
- **R7** No copied work or ready-made notebooks the student cannot explain.

### Level 1 (all compulsory)
- **L1** Seeded generator script: at least 20,000 transactions, at least 100 customers,
  at least 10 features of at least 4 types (numeric, categorical, timestamp, boolean),
  overall fraud rate between 1% and 3%.
- **L2** At least 3 distinct fraud patterns, including all compulsory ones for the
  scenario (velocity burst of 5 or more transfers within 10 minutes, new-device login
  flag, large night-time transfers) in addition to common patterns. Some fraud looks
  normal and some legitimate activity looks suspicious.
- **L3** Complete data dictionary: column, type, description, example, role (feature or label).
  Every field and every fraud pattern is described in the dictionary and the report.
- **L4** One public benchmark dataset approved by the instructor, licence checked and
  cited, used to repeat the pipeline as a second experiment.
- **L5** EDA: class balance, distributions, missing values and outlier checks (with
  `assert` statements), at least 4 plots with captions.
- **L6** Preprocessing inside a scikit-learn `Pipeline`/`ColumnTransformer` (scaling,
  encoding, time features), stratified train/test split, no data leakage.
- **L7** A simple baseline (majority class or single threshold rule), at least 2 supervised
  classifiers, at least 1 anomaly detector (Isolation Forest).
- **L8** At least one imbalance-handling method, with its effect reported.
- **L9** Held-out evaluation only: fraud-class precision, recall, F1, PR-AUC and confusion
  matrix, **one results table for all models**. Accuracy alone is not accepted.
- **L10** At least 6 business rules written as code, plus a rules table (condition, action,
  reason, false-positive risk).
- **L11** Decision logic combining model score and rules into Approve / Review / Block, a
  cost table (missed fraud versus manual review) and a justified threshold.
- **L12** `predict.py` scores a CSV of new transactions and writes the decision and reason
  for each.
- **L13** A test table proving each component and each rule works (input, expected,
  actual, screenshot or output), and at least 5 pytest unit tests.
- **L14** `README.md` with run instructions, `requirements.txt`, fixed seeds.
- **L15** Ethics note: harm from false positives (blocking genuine customers), fairness,
  limitations.

### Level 2
- **A1** Streamlit app: the user uploads a CSV **or** enters one transaction and sees
  decision, score and reason, plus summary charts (fraud by hour and by category).

### Deliverables
- **D1** One ZIP containing `src/` (generator, pipeline, `predict.py`), `notebooks/`,
  `tests/`, a **small sample** of data only, the saved model, `README.md`,
  `requirements.txt`, and the report PDF.
- **D2** Git repository link and final commit hash, written in the README and the report.
- **D3** PDF report with, in this order: cover page; introduction and scenario; data
  generation and data dictionary; EDA; preprocessing; models and settings; business rules
  table; results table with plots; cost analysis and decision logic; Level 2 design and
  results; test table with screenshots; ethics and limitations; problems faced and how
  they were solved; declaration of AI-tool use; conclusion; references (including dataset
  licences).

Marking uses the submitted work, a live in-lab demonstration and a short viva.

## 4. Experiment A: data specification

Defaults (all in `src/config.py`): `SEED=42`, 500 customers, 30,000 transactions, target
fraud rate 2%, 90 days from 2026-01-01, currency PKR.

### Raw columns
| Column | Type | Note |
|---|---|---|
| transaction_id | string | identifier |
| timestamp | datetime | source of time features |
| customer_id | string | identifier, used for history only |
| receiver_id | string | identifier, used for history only |
| txn_type | categorical | transfer, cash_out, cash_in, bill_payment, merchant_payment, mobile_topup |
| channel | categorical | app, ussd, agent |
| city | categorical | Pakistani city names, synthetic assignment |
| kyc_level | categorical | basic, verified |
| amount | numeric | PKR, skewed, depends on customer and type |
| balance_before | numeric | balance before this transaction, internally consistent |
| device_id | string | identifier |
| is_new_device | boolean | first time this customer uses the device |
| is_new_receiver | boolean | first time this customer pays the receiver |
| failed_pin_attempts | numeric | attempts before this transaction |
| account_age_days | numeric | age at transaction time |
| is_fraud | boolean | **label** |
| fraud_pattern | categorical | label metadata for analysis, **never a model input** |

Do not add post-transaction fields (such as balance after).

Initialise each customer's known devices and receivers with a warm-up history so that
`is_new_*` is not true for everyone at the start of the window.

### Fraud patterns (split fraud roughly evenly)
1. `velocity_burst` (compulsory): 5 to 10 transfers by one customer within 10 minutes.
2. `new_device_takeover` (compulsory flag): unseen device, often failed PINs, new
   receiver, large share of balance.
3. `night_large_transfer` (compulsory): 00:00 to 05:59, large for that customer.
4. `mule_receiver`: many different senders pay one receiver within 24 hours.
5. `amount_spike`: transfer or cash_out above 3 times the customer average, known device,
   daytime.

Every transaction in a fraud episode is labelled fraud.

### Realism (required by L2)
- At least 20% of fraud rows are stealthy: known device, normal hour, modest amount.
- At least 3% of legitimate rows look suspicious: genuine new phone, emergency night
  transfer, Eid or salary-day bursts, large rent or fee payment, popular receivers such as
  merchants or committee collectors.
- Inject about 1% missing values in `city` and `channel`, independent of the label, so
  imputation and missing-value checks are meaningful.
- No single feature may nearly separate the classes. Add a check that no feature alone has
  ROC-AUC above 0.95 on training data.
- Same seed gives an identical file. Use one `numpy.random.Generator` passed explicitly.

## 5. Features and leakage rules

Build all engineered features in **one shared module** (`src/features.py`) used by
training, `predict.py` and the dashboard:

`hour, day_of_week, is_weekend, is_night, txn_count_10min, txn_count_1h, amount_sum_1h,
seconds_since_prev_txn, cust_avg_amount_prior, amount_to_cust_avg, amount_to_balance,
distinct_senders_to_receiver_24h`

- History features are **causal**: only the current row and earlier rows. Never use
  `is_fraud` or `fraud_pattern` to compute a feature.
- `txn_count_10min` counts this customer's transfers in the trailing 10 minutes,
  including the current one.
- With fewer than 5 prior transactions, `cust_avg_amount_prior` and its ratio are missing.
- Time features are a custom transformer inside the `Pipeline`. History features are
  computed on the time-sorted data before splitting (label-free and past-only).
- IDs, raw timestamp, `is_fraud` and `fraud_pattern` never enter the model matrix.
- Imputers, scalers and encoders are fitted on training data only. Resampling, if used,
  applies to training folds only.

## 6. Experiment B: PaySim

- Expected at `data/raw/paysim.csv` (the original download may be named
  `PS_20174392719_1491204439457_log.csv`). Path configurable by CLI. Git-ignored.
- Columns: `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest,
  oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud`.
- Expected about 6,362,620 rows with 8,213 fraud (about 0.13%). Verify and report what you
  find. The 1 to 3% rule in L1 applies to Experiment A only; do not alter this ratio in
  validation or test.
- Licence: CC BY-SA 4.0. Source: kaggle.com/datasets/ealaxi/paysim1. Cite: E. A.
  Lopez-Rojas, A. Elmir, S. Axelsson, "PaySim: A financial mobile money simulator for
  fraud detection", EMSS 2016. PaySim is itself simulated.
- **Leakage:** the dataset provider says not to use `oldbalanceOrg, newbalanceOrig,
  oldbalanceDest, newbalanceDest` for fraud detection, because detected fraud is cancelled.
  Exclude all four. Exclude `isFlaggedFraud` as a feature (report it as an existing-rule
  baseline row). Do not use `nameOrig` or `nameDest` as features.
- Features: `type`, `amount`, log amount, `hour = step % 24` (state this as an
  assumption), `dest_is_merchant` (name starts with M), `dest_prior_txn_count`,
  `dest_prior_amount_sum`, `amount_to_dest_prior_mean` (strictly earlier steps only).
  Check how often `nameOrig` repeats before considering any sender history.
- Use explicit dtypes. Compute history on the full file, then take a seeded stratified
  sample of 1,000,000 rows (configurable), then split.
- Scores will probably be much lower than on Experiment A. That is an honest result.
  Do not restore the excluded columns to improve it.
- Business rules belong to the scenario and are not applied to PaySim.

## 7. Modelling and evaluation (both experiments)

- Split 60/20/20 train/validation/test, stratified, seed 42.
- Models: `DummyClassifier` (majority); a single threshold rule (ratio for A, amount for B,
  chosen on training data); Logistic Regression; Decision Tree; Random Forest; Isolation
  Forest (fitted without labels, score = `-score_samples`).
- Imbalance handling: compare `class_weight=None` with `"balanced"` for the supervised
  models, and default 0.5 threshold with a tuned threshold. Show both effects in a table.
- Small hyperparameter search only, with `StratifiedKFold` on training data.
- Choose models and thresholds on **validation only**. Freeze everything, then evaluate the
  test set. Never tune after seeing test results.
- Results table columns: experiment, model, imbalance method, threshold, precision,
  recall, F1, PR-AUC, TN, FP, FN, TP. For Experiment A add rows for "rules only" and
  "model + rules" (positive = Review or Block; PR-AUC not applicable to rules only).
- Plots: precision-recall curves, confusion matrix of the chosen model, cost against
  threshold.
- A near-perfect score (PR-AUC above 0.98) is a warning sign: investigate leakage or
  too-easy data using validation data, and document what you changed and why.
- A random stratified split can put parts of one burst in train and test. Keep the split
  (it is required) and state this under limitations.

## 8. Rules, decisions and cost (Experiment A)

Thresholds live in config. Rules are pure functions returning fired or not, with a reason.

| ID | Condition | Action | False-positive risk |
|---|---|---|---|
| R01 | transfer and txn_count_10min >= 5 | Block | Eid or salary distribution |
| R02 | new device and amount_to_cust_avg > 3 | Block | new phone plus big purchase |
| R03 | night, transfer, amount >= 50,000 | Review | family emergency |
| R04 | amount_to_cust_avg > 3 | Review | rent or fees |
| R05 | new device and new receiver | Review | new phone, new payee |
| R06 | failed_pin_attempts >= 3 | Review | forgetful user |
| R07 | transfer and distinct_senders_to_receiver_24h >= 10 | Review | committee or charity collector |
| R08 | account_age_days < 7 and amount >= 20,000 | Review | genuine new user |
| R09 | transfer or cash_out, new receiver, amount_to_balance >= 0.9 | Review | user emptying wallet |

**Decision:** the model gives Block if `score >= t_block`, Review if `score >= t_review`,
otherwise Approve. The final decision is the most severe of model and rule actions; rules
can only escalate. The reason lists every fired rule ID with plain-English text and the
model score against its threshold. Approved rows also get a reason.

**Cost table (stated assumptions, in config):**

| Outcome | Cost (PKR) |
|---|---|
| Fraud approved (missed) | the transaction amount |
| Fraud sent to Review | 100 (assume the reviewer catches it) |
| Fraud blocked | 0 |
| Legitimate approved | 0 |
| Legitimate sent to Review | 100 |
| Legitimate blocked | 500 |

Grid-search `t_review < t_block` on validation, minimising total cost of the combined
model and rules system. Report review rate and block rate, compare with "approve
everything", model only and rules only, and show sensitivity to review cost 50/100/200.

## 9. Interfaces

**predict.py**: `python -m src.predict --input new.csv --output decisions.csv`
- Input: raw columns without `is_fraud` or `fraud_pattern`. Validate columns and types and
  fail with a clear message.
- Output in input order: `transaction_id, fraud_score, decision, rules_fired, reason`.
- History features need the past. Save a label-free history snapshot with the model,
  merge it with the new rows in time order, and document the cold-start behaviour.
- Test that features computed here equal the features computed in training for the same
  rows.

**Dashboard** (`src/dashboard.py`): CSV upload and single-transaction form; decision,
score, reason; charts of flagged transactions by hour and by category (and actual fraud
when labels exist). It calls the same scoring function as `predict.py`. No duplicated
logic. Bad input shows a friendly error.

## 10. Layout and commands

```
AGENTS.md  PROGRESS.md  README.md  requirements.txt  pyproject.toml  .gitignore
data/raw/  data/generated/        (git-ignored)
data/sample/                      (small, committed, with attribution note)
src/        __init__ config generator features pipeline train evaluate
            benchmark rules decision predict dashboard  (.py)
notebooks/fraud_analysis.ipynb
tests/
models/                           (saved model + thresholds + history)
reports/    results/ figures/ report.md report.pdf
docs/       data_dictionary rules test_table ethics ai_usage viva_notes  (.md)
scripts/make_submission.py
```

Arch's system Python is newer than 3.12 and externally managed, so use `uv`:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
python -m src.generator
python -m src.train
python -m src.benchmark --input data/raw/paysim.csv
python -m src.predict --input data/sample/new_transactions.csv --output decisions.csv
python -m streamlit run src/dashboard.py
pytest -q
ruff check .
jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_analysis.ipynb
```

The README must also give the plain `python3.12 -m venv` and `pip` route for the
instructor. Pin exact installed versions in `requirements.txt`.

The notebook imports from `src/` rather than redefining logic. If the full PaySim file is
absent, it runs the benchmark cells on the committed sample, labelled "demo only", and
shows the saved full-run results.

## 11. Roadmap

Work in order, one phase at a time. A phase is finished only when its "done when" is
proven by real command output.

| # | Phase | Build | Done when |
|---|---|---|---|
| 0 | Setup | inspect folder and CSV header, env, skeleton, .gitignore, git init, PROGRESS.md | env works, `pytest` runs, first commit |
| 1 | Generator | config, generator, data dictionary, sample files, tests | L1 to L3 checked by tests; same seed, same output |
| 2 | Features and EDA | features.py, causality tests, EDA notebook section | 4+ captioned plots, assertions pass |
| 3 | Models | pipeline, split, baselines, models, imbalance study | validation table saved |
| 4 | Decisions | rules, decision logic, cost search, frozen thresholds, final test run | test results table saved; every rule tested both ways |
| 5 | Scoring | predict.py, saved model, end-to-end test | sample CSV scored with reasons |
| 6 | Benchmark | PaySim experiment | results saved; excluded columns proven absent by a test |
| 7 | Dashboard | Streamlit app | app starts; upload and single entry both work |
| 8 | Verification | full tests, test table, notebook run, README, clean-environment install | all commands above succeed from a fresh venv |
| 9 | Report | report.md to report.pdf, ethics, AI declaration, viva notes | every D3 section present; every number traceable |
| 10 | Submission | audit of all IDs, ZIP script, commit hash | audit table all PASS, ZIP contents listed |

## 12. Working rules

- At the end of each phase: run the checks, show the actual output, commit, update
  `PROGRESS.md` (done, decisions, open issues, next), explain in plain English what was
  built, give 3 likely viva questions with short answers, then **stop and wait**. Continue
  without stopping only if the student says so.
- **Never fabricate** results, outputs, screenshots, citations or history. Report numbers
  come only from files in `reports/results/` produced by code.
- Run code before claiming it works. If something fails, fix the cause. Do not weaken or
  delete a test to make it pass.
- Prefer simple, readable code the student can defend over clever code.
- Edit existing files with targeted changes, not full rewrites. When showing a change in
  chat, show the short snippet and where it goes.
- Ask before: using `sudo` or installing system packages, deleting files, pushing to a
  remote, or changing scope. Stay inside the project folder.
- No features beyond this file. No second Level 2 option.
- Make reasonable small decisions yourself and record them in `PROGRESS.md`. Ask only when
  the answer changes the result.

## 13. Code and test standards

- PEP 8 (`ruff`), docstrings on every module, class and function, type hints, small
  functions, no magic numbers (use config).
- Paths built with `pathlib` from the project root, overridable by CLI. No absolute paths.
- `random_state` set on every stochastic estimator and split.
- Tests cover: generator size, types, fraud rate, patterns and reproducibility; feature
  causality (appending future rows changes no earlier value); no leaked columns; each rule
  with a firing and a non-firing case including boundaries; decision precedence; cost
  function; `predict.py` end to end and bad input. At least 5 is required; do more.
- `docs/test_table.md`: ID, component or rule, input, expected, actual, pass/fail. Fill
  "actual" from real runs and attach real output.
- Screenshots: list exactly which ones the student must take (tests, predict run,
  dashboard views), leave clear `[SCREENSHOT: ...]` placeholders, and do not mark the
  report final while any remain.

## 14. Git, report and AI declaration

- Commit after each meaningful step with descriptive messages. No backdating or fake
  history. Never commit `.venv`, `data/raw/` or secrets.
- Final hash: commit the finished code, record that hash in README and report, then make a
  documentation-only commit and say that the hash refers to the code commit.
- Ask the student for the repository link. The student shares it with the instructor.
- Build the PDF with pandoc and typst (on Arch: `sudo pacman -S pandoc-cli typst`, ask
  first): `pandoc reports/report.md -o reports/report.pdf --pdf-engine=typst`. Check that
  tables and figures render.
- Write the report in simple student English, explaining why each choice was made.
  "Problems faced" uses only problems that really occurred (log them as they happen).
- Ethics covers: customers wrongly blocked (unpaid bills, urgent transfers), appeal and
  human review, fairness across city, channel and new accounts (one small false-positive
  rate table), privacy, synthetic-data limits.
- `docs/ai_usage.md`, updated as you go: your tool and model name; Claude (Anthropic) used
  to draft this file and the kickoff prompt; what each was used for; the kickoff prompt in
  full and every significant later prompt. Never understate AI involvement.
- `docs/viva_notes.md`: per file, what it does and why; likely questions (PR-AUC versus
  accuracy, leakage, class weights, Isolation Forest, threshold choice, rules versus
  model); a 5-minute demo script.

## 15. Final acceptance

Produce a table with every ID (R1 to R7, L1 to L15, A1, D1 to D3): status PASS or FAIL,
and evidence (file, test or command). List separately what only the student can do:
instructor approval of PaySim, confirming the scenario number, screenshots, sharing the
repository, rehearsing the viva. Do not report PASS without evidence.
