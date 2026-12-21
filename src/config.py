"""Shared project paths and constants.

All paths are built from the project root so the code works regardless of
the current working directory and never hard-codes absolute paths.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_GENERATED_DIR = DATA_DIR / "generated"
DATA_SAMPLE_DIR = DATA_DIR / "sample"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = REPORTS_DIR / "results"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Experiment A data-generation defaults (AGENTS.md section 4).
SEED = 42
N_CUSTOMERS = 500
N_TRANSACTIONS = 30_000
TARGET_FRAUD_RATE = 0.02
SIMULATION_START_DATE = "2026-01-01"
SIMULATION_DAYS = 90
CURRENCY = "PKR"
SAMPLE_SIZE = 300

# Raw categorical values.
TXN_TYPES = [
    "transfer",
    "cash_out",
    "cash_in",
    "bill_payment",
    "merchant_payment",
    "mobile_topup",
]
CHANNELS = ["app", "ussd", "agent"]
KYC_LEVELS = ["basic", "verified"]
CITIES = [
    "Karachi",
    "Lahore",
    "Islamabad",
    "Rawalpindi",
    "Faisalabad",
    "Multan",
    "Peshawar",
    "Quetta",
    "Hyderabad",
    "Gujranwala",
    "Sialkot",
    "Bahawalpur",
]

# Fraud pattern names used in the label metadata column.
FRAUD_PATTERNS = [
    "velocity_burst",
    "new_device_takeover",
    "night_large_transfer",
    "mule_receiver",
    "amount_spike",
]
LEGIT_PATTERN = "none"

# Operational definition of a "modest" amount for stealthy fraud (PKR).
STEALTH_AMOUNT_LIMIT_PKR = 5_000
