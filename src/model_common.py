"""Shared code for Student C's steps: feature groups, database access, data loading, table output."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# Feature groups in ablation order. Every model input is listed here exactly once.
FEATURE_GROUPS = {
    "priority": ["priority_code"],
    "station": ["station_code"],
    "time and calendar": ["hour", "minute_of_day", "weekday", "is_weekend", "month",
                          "day_of_year", "is_public_holiday"],
    "live queue": ["q_waiting", "q_waiting_long", "q_waiting_station", "q_waiting_same_or_higher",
                   "q_mean_age_min", "calls_last_hour", "calls_last_hour_station", "calls_last_3h",
                   "q_in_progress", "recent_dispatch_n", "recent_dispatch_delay_mean",
                   "recent_arrival_n", "recent_wait_mean"],
    "fire load": ["fire_open", "fire_open_station", "fire_last_hour"],
    "weather": ["temperature_2m", "precipitation", "precipitation_3h", "snowfall",
                "wind_speed_10m", "wind_gusts_10m"],
    "trolleys": ["trolleys_known", "trolleys_30d_avg_known"],
}
ALL_FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]
CATEGORICAL = ["priority_code", "station_code"]

# Outcome columns of the call itself. They are never read as model inputs (leakage).
LEAKAGE_COLUMNS = ["dispatched_at", "mobile_at", "arrived_at", "left_scene_at", "at_hospital_at",
                   "available_at", "closed_at", "dispatch_delay_min", "wait_min", "hospital_min",
                   "arrival_status"]

# Priority: Echo is most urgent, Omega least. Unknown priority is kept as its own category.
PRIORITY_ORDER = ["E", "D", "C", "B", "A", "O"]
PRIORITY_CODES = {p: i for i, p in enumerate(PRIORITY_ORDER)}
PRIORITY_UNKNOWN = len(PRIORITY_ORDER)
STATION_UNKNOWN = 0          # real station ids start at 1


def engine():
    return create_engine(config.DB_URL)


def input_feature_columns():
    """Columns of incident_features that the model reads (everything except the derived codes)."""
    return [c for c in ALL_FEATURES if c not in CATEGORICAL]


def load_calls(include_over_cap=False):
    """Ambulance calls that have a wait, joined to their features, with codes added.

    include_over_cap=False returns exactly the usable calls (wait_usable = 1).
    include_over_cap=True also returns the waits over 12 hours, for the cap sensitivity test.
    """
    cond = "i.wait_min IS NOT NULL AND i.wait_min >= 0" if include_over_cap else "i.wait_usable = 1"
    feats = ", ".join(f"f.{c}" for c in input_feature_columns())
    sql = f"""
        SELECT i.incident_id, i.year, i.received_at, i.priority, i.station_id, i.wait_min, {feats}
        FROM incidents i JOIN incident_features f USING (incident_id)
        WHERE i.service = 'ambulance' AND {cond}
    """
    df = pd.read_sql(sql, engine())
    df["priority_code"] = df["priority"].map(PRIORITY_CODES).fillna(PRIORITY_UNKNOWN).astype(int)
    df["station_code"] = df["station_id"].fillna(STATION_UNKNOWN).astype(int)
    df["priority"] = df["priority"].fillna("unknown")
    return df


def target(df, minutes=None):
    return (df["wait_min"] > (minutes or config.LONG_WAIT_MIN)).astype(int).to_numpy()


def split(df, train_years=None, valid_year=None, test_year=None):
    train_years = train_years or config.TRAIN_YEARS
    valid_year = valid_year or config.VALID_YEAR
    test_year = test_year or config.TEST_YEAR
    return (df[df["year"].isin(train_years)],
            df[df["year"] == valid_year],
            df[df["year"] == test_year])


def save_table(df, name, index=False):
    config.TAB_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=index, float_format="%.6f")
    print(f"  wrote {path.relative_to(config.ROOT)} ({len(df)} rows)")
    return path


def set_seed():
    np.random.seed(config.SEED)
