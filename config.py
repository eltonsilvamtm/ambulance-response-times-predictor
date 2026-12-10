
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
