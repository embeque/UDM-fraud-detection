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

# ---------------------------------------------------------------------------
# Modelling and evaluation defaults (Experiment A, Phase 3).
# ---------------------------------------------------------------------------
EXPERIMENT_A_NAME = "A (synthetic mobile wallet)"
EXPERIMENT_B_NAME = "B (PaySim)"

TRAIN_FRACTION = 0.6
VALIDATION_FRACTION = 0.2
TEST_FRACTION = 0.2

CV_FOLDS = 3
CV_SCORING = "average_precision"
N_JOBS = -1
DEFAULT_THRESHOLD = 0.5
MAX_SINGLE_FEATURE_AUC = 0.95
NEAR_PERFECT_PR_AUC_WARNING = 0.98

# Single threshold rule baseline for Experiment A: a ratio feature, with its
# threshold chosen on the training split by maximising F1.
RULE_BASELINE_FEATURE = "amount_to_balance"

# Small hyperparameter grids searched with StratifiedKFold on training data.
# scikit-learn 1.10 deprecates C in favour of alpha (alpha = 1 / C).
LR_PARAM_GRID = {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
DT_PARAM_GRID = {
    "model__max_depth": [4, 6, 8, None],
    "model__min_samples_leaf": [1, 10],
}
RF_PARAM_GRID = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [8, None],
}
SUPERVISED_MODELS = ["Logistic Regression", "Decision Tree", "Random Forest"]
CLASS_WEIGHT_OPTIONS: list[str | None] = [None, "balanced"]

# Isolation Forest is fitted without labels; these settings are fixed and not
# tuned with labels. Its threshold is still chosen on validation.
ISOLATION_FOREST_N_ESTIMATORS = 200
ISOLATION_FOREST_MAX_SAMPLES = "auto"
ISOLATION_FOREST_CONTAMINATION = "auto"

# Display/rounding settings for saved result tables.
METRIC_DECIMALS = 4
THRESHOLD_DECIMALS = 6

# ---------------------------------------------------------------------------
# Business rules, decisions and cost assumptions (Experiment A, Phase 4).
# ---------------------------------------------------------------------------
RULE_R01_MIN_TXN_COUNT_10MIN = 5
RULE_R02_AMOUNT_TO_CUST_AVG_MAX = 3.0
RULE_R03_NIGHT_AMOUNT_MIN_PKR = 50_000.0
RULE_R04_AMOUNT_TO_CUST_AVG_MAX = 3.0
RULE_R06_FAILED_PIN_MIN = 3
RULE_R07_DISTINCT_SENDERS_MIN = 10
RULE_R08_ACCOUNT_AGE_DAYS_MAX = 7
RULE_R08_AMOUNT_MIN_PKR = 20_000.0
RULE_R09_AMOUNT_TO_BALANCE_MIN = 0.9

# Cost assumptions in PKR (AGENTS.md section 8).
# Fraud approved costs the transaction amount, which is read from the row.
COST_FRAUD_REVIEW_PKR = 100.0
COST_FRAUD_BLOCKED_PKR = 0.0
COST_LEGIT_APPROVED_PKR = 0.0
COST_LEGIT_REVIEW_PKR = 100.0
COST_LEGIT_BLOCKED_PKR = 500.0
REVIEW_COST_SENSITIVITY_PKR = [50.0, 100.0, 200.0]

# Model selected on validation data (best PR-AUC and best tuned F1 among the
# supervised models) and threshold grid searched on validation.
FINAL_MODEL_NAME = "Random Forest"
FINAL_CLASS_WEIGHT: str | None = None
DECISION_THRESHOLD_MIN = 0.0
DECISION_THRESHOLD_MAX = 1.0
DECISION_THRESHOLD_STEP = 0.01
FINAL_MODEL_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
DECISION_THRESHOLDS_PATH = MODELS_DIR / "thresholds.json"
DECISION_SYSTEMS = ["Approve everything", "Rules only", "Model only", "Model + rules"]

# ---------------------------------------------------------------------------
# Prediction and saved history snapshot (Experiment A, Phase 5).
# ---------------------------------------------------------------------------
HISTORY_SNAPSHOT_PATH = MODELS_DIR / "history_snapshot.csv"
LABEL_COLUMNS = ["is_fraud", "fraud_pattern"]
PREDICTION_OUTPUT_COLUMNS = [
    "transaction_id",
    "fraud_score",
    "decision",
    "rules_fired",
    "reason",
]
PREDICTION_SCORE_DECIMALS = 6

# ---------------------------------------------------------------------------
# Experiment B: PaySim benchmark (Phase 6).
# ---------------------------------------------------------------------------
PAYSIM_DEFAULT_INPUT = DATA_RAW_DIR / "paysim.csv"
PAYSIM_SAMPLE_PATH = DATA_SAMPLE_DIR / "paysim_sample.csv"
PAYSIM_EXPECTED_ROWS = 6_362_620
PAYSIM_EXPECTED_FRAUD_ROWS = 8_213
PAYSIM_SAMPLE_SIZE = 1_000_000
PAYSIM_SAMPLE_ROWS = 10_000
PAYSIM_HOUR_MODULO = 24
PAYSIM_MERCHANT_PREFIX = "M"
PAYSIM_LOG_AMOUNT_OFFSET = 1.0
PAYSIM_RULE_BASELINE_FEATURE = "amount"

# Licence and citation details for the public benchmark dataset.
PAYSIM_LICENCE = "CC BY-SA 4.0"
PAYSIM_SOURCE = "https://www.kaggle.com/datasets/ealaxi/paysim1"
PAYSIM_CITATION = (
    "E. A. Lopez-Rojas, A. Elmir, S. Axelsson, \"PaySim: A financial mobile "
    "money simulator for fraud detection\", EMSS 2016"
)

# Small PaySim-specific hyperparameter grids. They are deliberately small
# because the sampled training split is large. The Random Forest maximum depth
# is bounded so the validation search remains practical on a laptop.
BENCHMARK_LR_PARAM_GRID = {"model__alpha": [0.1, 1.0, 10.0]}
BENCHMARK_DT_PARAM_GRID = {"model__max_depth": [4, 8, 12]}
BENCHMARK_RF_PARAM_GRID = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [8],
}
BENCHMARK_CV_N_JOBS = 1
BENCHMARK_RF_N_JOBS = -1
BENCHMARK_ISOLATION_FOREST_N_JOBS = -1
BENCHMARK_THRESHOLDS_PATH = MODELS_DIR / "paysim_thresholds.json"
