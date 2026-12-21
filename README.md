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

Phase 0 (setup) and Phase 1 (seeded generator, data dictionary, sample data and
generator tests) are complete. Later phases will add engineered features and EDA,
models, business rules, `predict.py`, the PaySim benchmark, the dashboard and the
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

## Checks

```bash
pytest -q
ruff check .
```

Run instructions for training, prediction and the dashboard will be added as those
components are built.
