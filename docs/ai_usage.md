# Declaration of AI-tool use

This file records all generative-AI use in the project (requirement R6). It is updated
as the project progresses. No AI output is treated as a result unless it was produced
and verified by running the project code.

## Tools and models used

| Tool | Model | Used for |
|---|---|---|
| Claude (Anthropic) | Not recorded in `AGENTS.md` | Per `AGENTS.md`, Claude was used to draft `AGENTS.md` and the kickoff prompt before this session. Update this row with the exact Claude model if known. |
| OpenCode coding agent | DeepSeek V4.1 Flash 1214 Free (`opencode/deepseek-v4.1-flash-free`) | Drafting project files, code and documentation in this repository, starting from Phase 0 (setup). All code is reviewed and run by the student. |

## Prompts

### 1. Kickoff prompt (Phase 0), 21 December 2026

Verbatim text of the prompt sent to the OpenCode agent:

```text
You are a senior Python data-mining engineer and my patient mentor. Together we will build
my university semester project: **Fraud and Suspicious Transaction Detection** for a
**mobile wallet app** (DS-505 Data Mining).

## Start here
Read `AGENTS.md` in this directory completely. It is the full specification: requirements
with IDs, data design, leakage rules, roadmap and definitions of done. You do not have the
course brief, so do not guess at requirements beyond that file.

## What we are building
1. A seeded generator of synthetic wallet transactions with realistic, non-trivial fraud.
2. Leakage-free preprocessing, a baseline, Logistic Regression, Decision Tree, Random
   Forest and Isolation Forest, with imbalance handling and fraud-focused metrics.
3. Business rules plus model score giving Approve / Review / Block with reasons, and a
   cost-based threshold.
4. `predict.py`, a Streamlit dashboard, tests, documentation and a PDF report.
5. A second experiment repeating the ML pipeline on the PaySim CSV I downloaded. PaySim is
   only the benchmark. It does not replace our generator, and its four balance columns
   must not be used.

## Roadmap
0 Setup → 1 Generator → 2 Features and EDA → 3 Models → 4 Rules, decisions and cost →
5 predict.py → 6 PaySim benchmark → 7 Dashboard → 8 Verification → 9 Report →
10 Audit and submission

## How we work
- One phase at a time. After each, show real command output, commit, update `PROGRESS.md`,
  explain what you built in simple English, ask me 3 viva questions (with answers), and
  wait for me to say "continue".
- Never invent results, screenshots, citations or commit history.
- Never tune anything on the test set. Treat suspiciously perfect scores as a bug.
- Keep code simple enough for me to explain line by line.
- Make targeted edits instead of rewriting whole files.
- Record my prompts and your role in `docs/ai_usage.md`, because the course requires
  declaring AI use.

## Your first task
Do Phase 0 only. Before creating anything, tell me:
1. your understanding of the project in a few lines,
2. what you found in this folder, including whether the PaySim CSV is present and its
   header matches,
3. your plan, plus any real conflict or missing information you see (such as my roll
   number).

Then set up the project, show that it works, commit, and stop.
```

### Phase 0 actions taken by the AI

- Inspected the folder and the PaySim CSV header and row count.
- Created the Git-ignored folder skeleton, `.gitignore`, `pyproject.toml`, a Python 3.12
  virtual environment (`.venv`) with frozen `requirements.txt`, `src/__init__.py`,
  `src/config.py`, `tests/test_setup.py`, `README.md`, `PROGRESS.md` and this file.
- Moved the downloaded PaySim CSV from `dataset/` to `data/raw/paysim.csv`.
- Ran `pytest -q` (4 passed) and `ruff check .` (all checks passed), then made the first
  commit. No results, screenshots or history were invented.

### 2. Prompt confirming roll number and starting Phase 1, 21 December 2026

Verbatim text of the prompt:

```text
yes this is my roll no 
continue
```

### Phase 1 actions taken by the AI

- Added Experiment A defaults and categorical values to `src/config.py`.
- Wrote `src/generator.py` (seeded generator with five fraud patterns, suspicious
  legitimate activity, warm-up history, missing values and consistent balances).
- Wrote `docs/data_dictionary.md`, `data/sample/README.md`, updated `README.md`, and
  wrote `tests/test_generator.py`.
- Ran the generator, `pytest -q` (19 tests passed) and `ruff check .` (all checks
  passed). Generated the full git-ignored dataset and the committed 300-row sample.
- No external data, citations, results or screenshots were invented.

### 3. Prompt to start Phase 2, 21 December 2026

Verbatim text of the prompt:

```text
continue
```

### Phase 2 actions taken by the AI

- Wrote `src/features.py` with the 12 engineered features from section 5 of
  `AGENTS.md`, a custom `TimeFeatureTransformer`, and causal history feature
  computation.
- Wrote `tests/test_features.py` and moved the shared generated-data fixture to
  `tests/conftest.py`.
- Built and executed `notebooks/fraud_analysis.ipynb` with EDA sections, assertions,
  seven captioned plots, and saved EDA tables/metrics to `reports/results/`.
- Ran `pytest -q` (28 tests passed), `ruff check .` (all checks passed) and the
  notebook execution through `jupyter nbconvert`. No results or screenshots were
  invented; all numbers come from the generated data and saved output files.

### 4. Prompt to start Phase 3, 21 December 2026

Verbatim text of the prompt:

```text
continue
```

### Phase 3 actions taken by the AI

- Extended `src/config.py` with split fractions, cross-validation settings, single
  feature AUC and near-perfect PR-AUC limits, ratio-rule baseline feature, small
  hyperparameter grids, class-weight options and fixed Isolation Forest settings.
- Wrote `src/pipeline.py` (causal history features before splitting, stratified
  60/20/20 split, shared `ColumnTransformer` pipeline with `TimeFeatureTransformer`,
  imputers, scaler and one-hot encoder, estimator factories).
- Wrote `src/evaluate.py` (score extraction, fraud-class metrics and confusion
  counts, F1 threshold tuning, result table helpers, PR-curve points).
- Wrote `src/train.py` (load data, training-split single-feature AUC screen,
  Dummy baseline, single ratio rule baseline, supervised models with both class
  weight options and grid search, Isolation Forest without labels, validation
  result tables and PR-curve plot).
- Updated `src/features.py` so `TimeFeatureTransformer` returns float columns and
  updated `tests/test_features.py`; added `tests/test_evaluate.py`,
  `tests/test_pipeline.py` and `tests/test_train.py`.
- Appended a Phase 3 validation section to `notebooks/fraud_analysis.ipynb` and
  re-executed it with `jupyter nbconvert` (0 errors, 8 embedded images).
- Ran the validation study, fixed scikit-learn 1.10 Logistic Regression deprecation
  warnings (`C` -> `alpha`), fixed a wrong hand-calculated test expectation, then
  re-ran `pytest -q` (46 passed), `ruff check .` (passed) and the notebook.
- No test metrics, screenshots, results or history were invented; validation
  numbers come from `reports/results/validation_results.csv` written by
  `python -m src.train`.

### 5. Prompt requesting compaction and starting Phase 4, 21 December 2026

Verbatim text of the prompt:

```text
compact the session data on each continue so you will not skip the during the session details. now continue to the next phase
```

### Phase 4 actions taken by the AI

- Read `AGENTS.md` and `PROGRESS.md` again at the start of the phase, including
  the Phase 4 requirements (rules, cost-based thresholds, frozen model, test
  evaluation and plots).
- Added Phase 4 constants to `src/config.py` (R01-R09 thresholds, cost table
  assumptions, review-cost sensitivity values, chosen model config and threshold
  grid, artifact paths).
- Wrote `src/rules.py` with nine pure rule functions R01-R09, rule metadata
  (condition, action, reason, false-positive risk), precedence, code/text helpers
  and `evaluate_rules`.
- Extended `src/evaluate.py` with hard-prediction metric helpers
  (`binary_metrics_from_predictions`, `make_hard_result_row`) for Rules only and
  Model + rules rows.
- Wrote `src/decision.py` with model/rule combination (rules only escalate),
  cost table functions, decision summary, exhaustive validation threshold search
  with deterministic tie-break, system comparison, review-cost sensitivity,
  cost-vs-threshold plot, rule hit counting, and freezing the chosen Random
  Forest pipeline and thresholds to `models/`.
- Fixed a real `KeyError` in the first run by making `evaluate_rules_frame`
  derive missing time features from `timestamp`; added a test for it.
- Extended `src/train.py` with `--final` to score the held-out test split once
  with the frozen model and thresholds, writing the 18-row test results table,
  test decision comparison, metadata, rule hit counts and test PR/confusion
  plots; no tuning on test.
- Added `tests/test_rules.py` (14 tests), `tests/test_decision.py` (11 tests) and
  two tests in `tests/test_evaluate.py`; corrected one test regex to match the
  actual clear error message; ran the full suite and lint.
- Appended the Phase 4 section and Figures 9-11 to
  `notebooks/fraud_analysis.ipynb`, corrected hand-typed draft caption numbers
  against saved CSVs (430 flagged test rows, 4.0% cost increase / PKR 2,420,
  legitimate flags 161->314), and re-executed the notebook.
- Wrote `docs/rules.md`, `docs/test_table.md` and generated
  `reports/results/rules_demo_output.txt` from real function calls. Updated
  `README.md`, `PROGRESS.md` (including a compact current-state block) and this
  declaration. All numbers come from code-produced files; no results or
  screenshots were invented.

### 6. Prompt to start Phase 5, 21 December 2026

Verbatim text of the prompt:

```text
continue
```

### Phase 5 actions taken by the AI

- Added Phase 5 config values (`HISTORY_SNAPSHOT_PATH`, `LABEL_COLUMNS`,
  `PREDICTION_OUTPUT_COLUMNS`, `PREDICTION_SCORE_DECIMALS`) and shared helpers
  in `src/pipeline.py` for preparing model frames, prediction feature matrices
  and the label-free history snapshot.
- Updated `src/decision.py` to save `models/history_snapshot.csv` alongside the
  frozen model and thresholds and record snapshot metadata in
  `models/thresholds.json`; re-ran `python -m src.decision` (same model and
  thresholds) and `python -m src.train --final` (identical test result files).
- Wrote `src/predict.py` with strict input validation, snapshot merge and
  idempotent replacement, shared causal feature computation, rule/model
  decision combination, plain-English reasons for every row, CLI
  `python -m src.predict --input ... --output ...`, and reusable
  `score_transactions` / `predict_dataframe` helpers for the future dashboard.
- Created `data/sample/new_transactions.csv` from the committed sample without
  labels and updated its README.
- Added `tests/test_predict.py` (10 tests); fixed the optional missing
  `city`/`channel` validation bug and the pandas mixed-timestamp warning found
  by real runs.
- Updated `README.md`, `docs/test_table.md`, `PROGRESS.md` (compact current
  state and Phase 5 section) and this declaration. All outputs and numbers come
  from real command runs; no screenshots or results were invented.

### 7. Prompt to start Phase 6, 29 December 2026

Verbatim text of the prompt:

```text
continue
```

### Phase 6 actions taken by the AI

- Re-read `AGENTS.md` and `PROGRESS.md`, inspected the full PaySim CSV and
  verified 6,362,620 rows, 8,213 fraud (0.1291%), 16 `isFlaggedFraud` rows (all
  fraud), 6,353,307 unique `nameOrig` values, 9,298 repeated senders (18,611
  rows, 0.2925%), 743 steps (1-743), no missing values in working columns and
  16 non-positive amounts.
- Added Phase 6 constants to `src/config.py`: PaySim default input and sample
  paths, expected row/fraud counts, 1,000,000-row sample size, 24-hour step
  assumption, licence/source/citation, small benchmark hyperparameter grids,
  runtime parallelism settings and `models/paysim_thresholds.json`.
- Wrote `src/benchmark.py`: explicit-dtype loader that validates all 11 raw
  columns then reads only working columns (so the four balance columns are never
  loaded); dataset summary with `nameOrig` repetition check; causal
  destination-history features using strictly earlier steps on the full file;
  seeded stratified sample then 60/20/20 split; preprocessing pipeline; Dummy,
  single amount rule (threshold on training), existing `isFlaggedFraud`
  baseline, LR/DT/RF with both class-weight options and default/tuned thresholds
  via small StratifiedKFold searches, and Isolation Forest; validation-only
  selection/freeze then single test evaluation; result tables, metadata, three
  plots and demo-only no-write mode.
- Added `write_paysim_sample` and generated the committed
  `data/sample/paysim_sample.csv` (10,000 rows, seed 42 stratified, 13 fraud,
  0 flagged, 757 KB); updated `data/sample/README.md` with PaySim attribution
  (CC BY-SA 4.0, Kaggle source, EMSS 2016 citation).
- Added `tests/test_benchmark.py` with 12 tests covering explicit dtypes, loader
  errors, excluded columns, strictly causal destination features, stratified
  sampling, split, amount rule training-only threshold, existing-rule baseline,
  preprocessing/estimator factories, sample attribution, demo-only run and saved
  full-run outputs. Fixed two real issues found by runs/tests (the missing-column
  test fixture omitted some columns and the sample README lacked attribution)
  and corrected the repeated-sender row count expectation from 18,610 to the
  actual 18,611.
- Ran `.venv/bin/python -m src.benchmark --input data/raw/paysim.csv` (several
  minutes due to Random Forest on 600,000 training rows) and verified the real
  outputs: sample 1,000,000 rows / 1,291 fraud; split 600,000/200,000/200,000
  (775/258/258 fraud); chosen Random Forest `none` (`max_depth=8`,
  `n_estimators=100`), validation-tuned threshold 0.21918, validation PR-AUC
  0.4870, held-out test PR-AUC 0.4985, precision 0.6842, recall 0.4031,
  F1 0.5073, TN 199,694, FP 48, FN 154, TP 104; no near-perfect PR-AUC warning
  (max validation 0.4870/test 0.4985, limit 0.98).
- Extended `notebooks/fraud_analysis.ipynb` with Section 11 and Figures 12-14
  (10 new cells -> 60 cells); implemented the full-file-present saved-results
  branch and absent-file "demo only" sample branch; re-executed with
  `jupyter nbconvert` (0 errors, 14 embedded images).
- Updated `README.md`, `docs/test_table.md` (rows T42-T53, suite output and
  benchmark command output), `PROGRESS.md` and this declaration. Verification:
  `pytest -v --tb=short` -> 95 passed (final check 50.42s); `ruff check .` -> All
  checks passed. No results, screenshots, history or ticket approvals were invented.

### 8. Continuation prompt after the background benchmark run, 30 December 2026

Verbatim text of the prompt:

```text
continue
```

### Continuation actions taken by the AI

- Completed the notebook benchmark section and executed it (60 cells, 0 errors,
  14 embedded figures), verified the saved full-run tables and metadata, and
  recorded the real benchmark outputs in `docs/test_table.md`, `PROGRESS.md`,
  `README.md` and this declaration.
- Ran final verification checks (`ruff check .`, `pytest -v --tb=short` -> 95
  passed in 50.42s) after all edits; no code or results were fabricated.

### 9. Prompt to start Phase 7, 30 December 2026

Verbatim text of the prompt:

```text
continue
```

### Phase 7 actions taken by the AI

- Re-read `AGENTS.md` and `PROGRESS.md`, inspected `src/predict.py`,
  `src/config.py`, sample CSVs and Streamlit testing support.
- Wrote `src/dashboard.py` (Streamlit app, Level 2 option A): path bootstrap,
  cached artifact loading from `predict.load_scoring_artifacts`, upload CSV
  reading with friendly errors, optional label parsing/stripping (labels never
  passed to scoring), scoring through `predict.validate_prediction_frame` and
  `predict.score_transactions`, decision table, flagged-by-hour and
  flagged-by-category charts with actual-fraud comparison when labels exist,
  single-transaction form showing decision/score/rules/reason, and sidebar
  frozen thresholds.
- Added `tests/test_dashboard.py` (11 tests) covering helpers, shared scoring
  equality, charts with/without labels, CSV errors, single-transaction scoring
  and rules, Streamlit `AppTest` app start/form/upload/bad-input checks and the
  saved demo results file.
- Generated `reports/results/dashboard_demo.json` from real helper runs on the
  committed 300-row labelled sample and default/suspicious single inputs.
- Added notebook Section 12 (62 cells total) and re-executed the notebook
  (0 errors, 14 embedded figures).
- Updated `README.md` dashboard instructions/results, `docs/test_table.md`
  (suite output 106 passed in 62.03s, rows T54-T64, Streamlit health check),
  `PROGRESS.md` and this declaration.
- Verification: `.venv/bin/ruff check .` passed; `.venv/bin/python -m pytest -v
  --tb=short` -> 106 passed in 62.03s; headless Streamlit health `ok`, HTTP 200.
  Screenshots remain student placeholders and were not fabricated.

### 10. Prompt to start Phase 8, 30 December 2026

Verbatim text of the prompt:

```text
continue
```

### Phase 8 actions taken by the AI

- Re-read `AGENTS.md` and `PROGRESS.md`; checked `.gitignore`, pinned
  `requirements.txt`, README environment section and test table.
- Recorded SHA-256 hashes for the 59 committed/ignored model, result, figure and
  sample files before verification.
- Created a fresh Python 3.12.16 environment with `uv` outside the project and
  installed `requirements.txt` (127 packages), then re-ran every AGENTS section
  10 command: generator, train, decision, train --final, predict (valid input
  and missing file), full PaySim benchmark, headless Streamlit server (health
  `ok`, HTTP 200), `ruff check .`, `pytest -v --tb=short` (106 passed in 68.76s)
  and notebook execution (62 cells, 0 errors, 14 images).
- Verified 0 differences in the 59 saved artifact hashes after the runs, and
  confirmed the notebook diff was execution-timestamp only before restoring the
  committed notebook.
- Updated `README.md` (Phase 8 status and verification note),
  `docs/test_table.md` (row T65 plus clean-environment verification section
  with real outputs), `PROGRESS.md` (Phase 8 section, compact state) and this
  declaration.
- Started a separate plain `python3.12 -m venv` + `pip` trial but stopped it
  after repeated network download interruptions; did not claim it passed.

### 11. Prompt to start Phase 9, 30 December 2026

Verbatim text of the prompt:

```text
continue
```

### Phase 9 actions taken by the AI

- Re-read `AGENTS.md`, `PROGRESS.md`, `README.md`, `reports/results/`, `docs/`
  and the existing notebook/results so every report number came from saved
  result files or real command output.
- Added `scripts/fairness_fpr.py` to compute held-out false-positive rates by
  city, channel and account age from the frozen model and thresholds; saved the
  19-row table `reports/results/test_fairness_fpr.csv` (overall 314/5,880
  legitimate test rows flagged = 5.34%).
- Wrote `reports/report.md` in simple student English with the AGENTS section 3
  D3 order: cover page, introduction and scenario, data generation and full
  data dictionary, EDA, preprocessing, models and settings, business rules
  table, results tables and 14 embedded figures, cost analysis and decision
  logic, Level 2 design and results, 65-row test table with screenshot
  placeholders, ethics and limitations (including the FPR table), real problems
  faced, AI-tool declaration, conclusion and references with the PaySim CC
  BY-SA 4.0 licence. The cover and report status stay marked draft while
  screenshot, repository-link and final-code-hash placeholders remain.
- Wrote `docs/ethics.md` (false positives, human review and appeal,
  transparency, privacy, full fairness table, limitations) and
  `docs/viva_notes.md` (per-file guide, likely viva questions with real
  numbers, 5-minute demo script, student checklist).
- Built `reports/report.pdf` with the exact command
  `pandoc reports/report.md -o reports/report.pdf --pdf-engine=typst` (pandoc
  3.8, typst 0.15.1 already installed; no system packages were installed).
- Fixed three real issues found while building: added `pythonpath = ["."]` to
  `pyproject.toml` so bare `pytest -q` works; added YAML metadata fonts
  (`Liberation Serif`, `Liberation Mono`) so the plain pandoc/typst command
  works; tuned table widths and inserted zero-width break opportunities in
  long inline code tokens, and made table figures breakable across pages by
  overriding `figure` in the report header includes, so wide/long tables are
  legible instead of overlapping. Rebuilt and inspected the rendered pages
  (final PDF is 27 pages with 14 figures).
- Updated `reports/report.md` Section 12 with the real Phase 9 problems (`pytest
  -q` import error, PDF font fallback, table layout fixes) and kept all
  screenshots as explicit student placeholders.
- Verification: rebuilt PDF; `pdftotext`/`pdfinfo` confirmed all 15 report
  sections and 14 figure captions; `ruff check .` and `pytest` passed.
- Did not fabricate screenshots, a repository link or a final commit hash.

## Pending updates

Add every significant later prompt and the corresponding AI actions at the end of each
phase.
