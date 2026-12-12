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
| 6 | `src/check_input.py` | Stops if a model input table or feature column is missing, or feature rows differ from ambulance calls | `incidents`, `incident_features`, `stations` | nothing |
| 7 | `src/06_models.py` | Baselines, LightGBM, every experiment of the evaluation | `incidents`, `incident_features` | tables `model_runs`, `predictions`, `model_feature_importance`; result tables in section 6 |
| 8 | `src/figures_c.py` | Model figures | result tables, `predictions` | `outputs/figures/c1_*.png` to `c7_*.png` |


Shared code: `src/common.py` (database, download, table output), `src/timeutils.py`
(timestamp rebuilding), `src/features_live.py` (live-queue and fire-load features).

All settings (paths, date range, thresholds, caps, seed, model settings) are in `config.py`.

## 4. Inputs

#Student A must fill this part

## 5. Data Wrangling

#Student B must fill this part

## 6. Outputs and how to reproduce each one

Every model result carries a `run_id` (`<batch>-<n>`). The same id is a row of the table
`model_runs` in `data/dfb.sqlite` (also `outputs/tables/model_runs.csv`) with the model's
settings, training years and metrics. Every table and figure below names the run ids it shows.

`python run.py` rewrites all of them. On a database that already holds the cleaned tables and
features, the model steps can be run on their own:

```bash
python run.py --student-c           # steps 6-8, about 5 minutes
python src/06_models.py --quick     # trains on 20% of the training years, to check that it runs
python -m pytest tests              # leakage, split and target checks (no database needed)
```

Settings (split years, 60-minute threshold, 12-hour cap, LightGBM grid) are in the Student C block
of `config.py`; feature groups are defined once, in `FEATURE_GROUPS` in `src/model_common.py`.
Method and details: `README_STUDENT_C.md`.

| Output (`outputs/tables/`, `outputs/figures/`) | What it shows | Written by |
|---|---|---|
| `split_counts.csv` | calls and long-wait share in train (2016-2023), tuning (2024) and test (2025) | `06_models.py` |
| `model_tuning.csv` | the four LightGBM settings compared on 2024 | `06_models.py`, `tune()` |
| `model_results.csv`, `c1_roc_test.png` | two baselines against LightGBM: AUC, average precision, Brier score, precision and recall at the alert threshold | `headline()` |
| `ablation_add_group.csv`, `ablation_drop_group.csv`, `c2_ablation.png` | which information predicts a long wait: groups added one at a time, and removed one at a time | `ablation()` |
| `calibration.csv`, `c3_calibration.png` | predicted against observed share of long waits | `calibration()` |
| `subgroups.csv`, `c4_subgroups.png` | results by priority, station, hour and weekday | `subgroups()` |
| `drift_test.csv`, `c5_drift.png` | models trained on 2016-2019 and 2022-2023, tested on 2025 | `drift()` |
| `shap_features.csv`, `shap_groups.csv`, `c6_shap.png` | contribution of each feature and feature group (Tree SHAP) | `contributions()` |
| `threshold_sensitivity.csv`, `c7_threshold_sensitivity.png` | 30 and 90 minutes as the long-wait definition | `threshold_sensitivity()` |
| `cap_sensitivity.csv` | 6-hour cap and no cap | `cap_sensitivity()` |
| `error_analysis_profile.csv`, `error_analysis_examples.csv` | the 1,000 most confident misses and false alarms | `error_analysis()` |
| `model_feature_importance.csv` | LightGBM gain per feature | `headline()` |
| `outputs/models/lgbm_main.txt` | the final LightGBM model | `headline()` |
| table `predictions` | 2025 scores of the baselines and LightGBM, per call | `06_models.py` |

