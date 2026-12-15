
"""
Shared project configuration.

Project: Ambulance Response Times in Dublin
Student A - Data Acquisition and Database Design
"""

import os
from pathlib import Path


# Project directories

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

SQL_DIR = ROOT / "sql"
SRC_DIR = ROOT / "src"

OUT_DIR = ROOT / "outputs"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"


# Database configuration

DB_PATH = DATA_DIR / "dfb.sqlite"

DB_URL = os.environ.get(
    "P8_DB_URL",
    f"sqlite:///{DB_PATH}"
)


# Study period

START_DATE = "2016-01-01"
END_DATE = "2025-12-31"

START_YEAR = 2016
END_YEAR = 2025


# Time configuration

LOCAL_TIMEZONE = "Europe/Dublin"
WEATHER_TIMEZONE = "UTC"


# Study location

DUBLIN_LATITUDE = 53.3498
DUBLIN_LONGITUDE = -6.2603


# Predictive modelling settings

LONG_WAIT_MINUTES = 60
RANDOM_SEED = 42


# Expected raw dataset sizes

EXPECTED_AMBULANCE_ROWS = 799993
EXPECTED_FIRE_ROWS = 109724
EXPECTED_TROLLEY_DAYS = 3653
EXPECTED_TROLLEY_VALUES = 7306
EXPECTED_WEATHER_ROWS = 87672



# Student B: cleaning and features

YEARS = list(range(START_YEAR, END_YEAR + 1))
LOCAL_TZ = LOCAL_TIMEZONE
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain",
                "snowfall", "wind_speed_10m", "wind_gusts_10m"]

# Timestamp rebuilding. A stage whose time of day is earlier than the latest
# stage so far by at least this many hours is taken to be on the next day.
ROLLOVER_MIN_BACKSTEP_HOURS = 6.0

# Live-queue and fire-load features (minutes)
QUEUE_WINDOW_MIN = 180        # a call counts as waiting for at most 3 hours
QUEUE_LONG_WINDOW_MIN = 720   # second queue count: calls waiting 3 to 12 hours
RECENT_WINDOW_MIN = 60
BUSY_CAP_MIN = 360            # an incident counts as in progress for at most 6 hours
FIRE_OPEN_CAP_MIN = 720       # a fire incident counts as open for at most 12 hours

# The 8 am trolley count for a day is treated as known from this local hour on
# that day; earlier calls use the previous day's count.
TROLLEY_KNOWN_FROM_HOUR = 12


# Student C: models and evaluation

INPUT_DB = DATA_DIR / "input" / "features_tables.sqlite"   # optional copy of Student B's tables, never changed

LONG_WAIT_MIN = LONG_WAIT_MINUTES       # a call waits long if call received -> arrival at scene > 60 minutes
WAIT_CAP_MIN = 12 * 60                  # waits above 12 hours are treated as recording errors and excluded
THRESHOLD_SENSITIVITY_MIN = [30, 90]
CAP_SENSITIVITY_MIN = [6 * 60, None]    # None = no cap

# split by year, never at random
TRAIN_YEARS = list(range(2016, 2024))   # 2016-2023
VALID_YEAR = 2024                       # tuning and early stopping
TEST_YEAR = 2025                        # used once, for the final numbers

# drift test: training windows, all tested on TEST_YEAR
DRIFT_WINDOWS = {
    "2016-2019 (pre-pandemic)": list(range(2016, 2020)),
    "2022-2023 (recent)": [2022, 2023],
    "2016-2023 (main)": TRAIN_YEARS,
}

SEED = RANDOM_SEED
LGBM_BASE = dict(
    objective="binary",
    learning_rate=0.05,
    n_estimators=2000,          # upper bound; early stopping on VALID_YEAR picks the real number
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=-1,
    verbose=-1,
)
# grid searched on VALID_YEAR (AUC); the best setting is used everywhere else
LGBM_GRID = [
    dict(num_leaves=31, min_child_samples=100),
    dict(num_leaves=63, min_child_samples=100),
    dict(num_leaves=127, min_child_samples=200),
    dict(num_leaves=255, min_child_samples=400),
]
EARLY_STOPPING_ROUNDS = 100

SUBGROUP_MIN_N = 200        # subgroups smaller than this get no AUC
SHAP_SAMPLE = 20000         # test calls used for feature contributions
ERROR_TOP_N = 1000          # most confident mistakes of each kind for the error analysis


# Ensure required directories exist

for directory in [
    DATA_DIR,
    RAW_DIR,
    SQL_DIR,
    SRC_DIR,
    OUT_DIR,
    TAB_DIR,
    FIG_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )
