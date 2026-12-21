# DS-505 Fraud and Suspicious Transaction Detection

Individual Data Mining project (DS-505, MNS University of Agriculture, Multan).

- **Student:** Embeque
- **Roll number:** 4601 (to be confirmed)
- **Scenario:** No. 1, Mobile wallet app
- **Level 2 option:** A, Streamlit dashboard

The project uses a seeded synthetic dataset for a mobile wallet app (Experiment A, the
main experiment), plus the public PaySim dataset as a benchmark (Experiment B).
PaySim is simulated data and is only used to validate the pipeline.

## Status

Phase 0 (setup) is complete. Later phases will add the generator, EDA, models, business
rules, `predict.py`, the PaySim benchmark, the dashboard, tests and the report.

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

## Checks

```bash
pytest -q
ruff check .
```

Run instructions for the generator, training, prediction and dashboard will be added
as those components are built.
