# Progress

## Phase status

| Phase | Name | Status | Evidence |
|---|---|---|---|
| 0 | Setup | Done | `pytest -q` passes (4 tests), `ruff check .` passes, first commit made |
| 1 | Generator | Pending | |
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
- Confirm the roll number `4601` (it determines the repository name
  `DS-505-project-4601`).
- GitHub repository link (not needed until the README/report are finalised).
- Instructor approval of the PaySim dataset and confirmation of Scenario 1 /
  Level 2 option A are student responsibilities.

### Next
Phase 1: `src/config.py` data parameters, seeded generator for Experiment A
(30,000 transactions, 500 customers, ~2% fraud, 5 fraud patterns), data dictionary,
sample data, and generator tests.
