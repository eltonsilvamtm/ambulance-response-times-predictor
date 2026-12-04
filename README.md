# Ambulance response times in Dublin predictor

A complete pipeline for the project which download four public datasets, 
stores them raw, clean them, build features, train and
evaluate models, and write tables and figures. Results are in `RESULTS.md`.

## 1. Environment

- Python 3.11 or later (built and run with 3.13).
- Packages: see `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Database

This build uses **SQLite**, but PostgreSQL can also be used.
The database is reached only through SQLAlchemy,
and the address is one setting in `config.py`:

```python
DB_URL = os.environ.get("P8_DB_URL", f"sqlite:///{DB_PATH}")
```

To use PostgreSQL instead, start a server, install `psycopg[binary]`, and set

```bash
export P8_DB_URL=postgresql+psycopg://postgres:<password>@localhost:5432/dfb
```

`sql/schema.sql` uses only SQL that both engines accept. The PostgreSQL path has **not**
been run; only SQLite has been tested.

## 3. How to run

```bash
python run.py             # run every step, overwriting tables and outputs
```

`run.py` runs the steps in order. Each step can also be run on its own (`python src/clean.py`).

| Order | Script | What it does | Reads | Writes |
|---|---|---|---|---|
| 3 | `src/clean.py` | Reference tables; rebuilds full timestamps; quality flags; cleaned `incidents` | raw tables | tables `stations`, `station_aliases`, `priority_codes`, `calendar`, `weather_hourly`, `incidents`; all other `dq_*.csv`; `row_counts_by_stage.csv` |
| 4 | `src/features.py` | One feature row per ambulance call; leakage checks | `incidents`, `calendar`, `weather_hourly` | table `incident_features`; `leakage_checks.csv`, `feature_coverage.csv` |
| 5 | `src/trends.py` | Ten-year trends; daily summary; hospital time against trolleys | `incidents`, `incident_features`, `calendar` | table `daily_summary`; `trend_*.csv`, `hospital_trolley_*.csv`, `wait_by_*.csv`, `weekday_pattern.csv` |


Shared code: `src/common.py` (database, download, table output), `src/timeutils.py`
(timestamp rebuilding), `src/features_live.py` (live-queue and fire-load features).

All settings (paths, date range, thresholds, caps, seed, model settings) are in `config.py`.

## 4. Inputs

#Student A must fill this part

## 5. Data Wrangling

#Student B must fill this part

## 6. Outputs and how to reproduce each one

#Student C must fill this part

