# Ambulance response times in Dublin predictor

The complete pipeline for the project. It downloads four public datasets, stores them raw,
cleans them, builds features, trains and evaluates models, and writes tables and figures to
`outputs/`.

Each student's part is described in more detail in its own file:

| Part | Owner | Details |
|---|---|---|
| Data acquisition, database and statistical analysis | Student A | `README_STUDENT_A.md` |
| Cleaning and features | Student B | `README_STUDENT_B.md` |
| Models and evaluation | Student C | `README_STUDENT_C.md` |

## 1. Environment

- Python 3.11 or later (built and run with 3.13.15, see `python_version.txt`).
- Packages: `requirements.txt` (version ranges). The exact versions used are in `requirements-lock.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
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

The table layouts are in two files that use only SQL both engines accept:

- `sql/schema.sql`: the raw tables (Student A);
- `sql/schema_input.sql`: `stations`, `incidents` and `incident_features`, the tables the models read (Students B and C).

The PostgreSQL path has **not** been run; only SQLite has been tested.

## 3. How to run

```bash
python run.py                 # every step; the database is rebuilt from the downloaded files
python run.py --fresh         # the same, after also deleting outputs/tables and outputs/figures
python run.py --student-a     # acquisition, ingestion and Student A's analysis
python run.py --student-b     # cleaning and features, on a database that holds the raw tables
python run.py --student-c     # models, on a database that holds Student B's tables
```

A full run and `--student-a` delete `data/dfb.sqlite` first, because the ingestion step adds rows
to the raw tables instead of replacing them. Downloaded files in `data/raw/` are kept.
`--fresh` cannot be combined with a `--student` option. The run stops at the first step that fails,
and writes the seconds per step to `outputs/tables/runtime.csv`.

`run.py` runs the steps below in this order. Each step can also be run on its own, for example
`python src/03_clean.py`. The numbers in the file names follow the team's six stages; Student A's
analysis (`05`) only reads the raw tables, so it runs straight after ingestion.

| Part | Script | What it does |
|---|---|---|
| A | `src/01_acquire.py` | Inspects the DFB catalogue on Smart Dublin, downloads the DFB ambulance and fire files and records their SHA-256 hashes, checks the raw CSV files and the years they cover, downloads CSO table KTA02 (hospital trolleys) and turns it into one row per day, and downloads hourly Dublin weather from Open-Meteo |
| A | `src/02_ingest.py` | Loads every file unchanged into the raw tables |
| A | `src/05_data_analysis.py` | Validates the raw database, draws its entity-relationship diagram, exploratory trends, statistical tests on missing arrival times, national trolley counts against Dublin response times, adjusted regression and sensitivity checks |
| B | `tests/test_rollover.py` | Ten hand-built cases for the midnight rule |
| B | `src/03_clean.py` | Reference tables, full timestamps, quality flags; cleaned `incidents` |
| B | `src/04_features.py` | One feature row per ambulance call; leakage checks |
| B | `src/figures_data_quality.py` | Data-quality figures and the pipeline diagram |
| C | `src/check_input.py` | Stops if a model input table or feature column is missing, or feature rows differ from ambulance calls |
| C | `src/06_models_evaluation.py` | Baselines, LightGBM, every experiment of the evaluation |
| C | `src/figures_models.py` | Model figures |

Shared code and settings:

- `config.py`: every setting (paths, date range, thresholds, caps, seed, model settings), in one block per student;
- `src/common.py`: database and table-output helpers, and the constants shared by cleaning and features;
- `src/model_common.py`: the feature groups (`FEATURE_GROUPS`) and data loading for the models;
- `tools/refresh_input.py`: copies Student B's three model input tables into `data/input/features_tables.sqlite`.

## 4. Inputs

Four public datasets, 1 January 2016 to 31 December 2025:

| Dataset | Provider | Records |
|---|---|---:|
| Ambulance incidents | Dublin Fire Brigade, [Smart Dublin](https://data.smartdublin.ie/dataset/fire-brigade-and-ambulance) | 799,993 |
| Fire incidents (no file published for 2024) | Dublin Fire Brigade, Smart Dublin | 109,724 |
| Daily hospital trolley counts, two measures | Central Statistics Office, [table KTA02](https://data.cso.ie/table/KTA02) | 7,306 |
| Hourly weather for Dublin, in UTC | [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) | 87,672 |

The downloaded files are kept in `data/raw/` and loaded unchanged into five raw tables:
`source_manifest` (13 rows, one per file, with its URL and SHA-256 hash),
`raw_ambulance_incidents`, `raw_fire_incidents`, `raw_trolleys` and `raw_weather`.
Sources, provenance and the database design: `README_STUDENT_A.md`.

## 5. Data wrangling

`src/03_clean.py` turns the raw tables into cleaned tables, and `src/04_features.py` builds the
table the models read. Full details: `README_STUDENT_B.md`.

- **Stations:** every published spelling is matched to one of 14 stations (`station_aliases`).
- **Priorities:** every published code is mapped to the six levels Omega to Echo, or to unknown (`priority_codes`).
- **Full timestamps:** the files give a date and eight times of day per call. A time of day that steps
  back 6 hours or more from the stage before is read as a midnight crossing; a smaller step back is
  kept and flagged as out of order. Times are then converted from Irish local time to UTC, so the
  daylight-saving changes give correct durations.
- **Calendar and weather:** one row per day with public holidays and the trolley counts (`calendar`),
  and typed hourly weather (`weather_hourly`).
- **Cleaned incidents:** 909,717 ambulance and fire incidents with durations and quality flags. Of the
  799,993 ambulance calls, 673,212 are usable for the wait target: 126,676 have no arrival time,
  37 arrive before the call after the rebuild, and 68 wait over 12 hours.
- **Features:** 33 features in seven groups (priority, station, time and calendar, live queue,
  fire load, weather, trolleys), one row per ambulance call (`incident_features`). A feature uses
  only what was known when the call was received. Four leakage checks run every time; all found
  0 mismatches (`outputs/tables/leakage_checks.csv`).

## 6. Outputs and how to reproduce each one

Every model result carries a `run_id` (`<batch>-<n>`). The same id is a row of the table
`model_runs` in `data/dfb.sqlite` (also `outputs/tables/model_runs.csv`) with the model's
settings, training years and metrics. Every table and figure below names the run ids it shows.

`python run.py` rewrites all of them. On a database that already holds the cleaned tables and
features, the model steps can be run on their own:

```bash
python run.py --student-c           # the three model steps, about 5 minutes
python src/06_models_evaluation.py --quick     # trains on 20% of the training years, to check that it runs
python -m pytest tests              # midnight rule, leakage, split and target checks (no database needed)
```

Settings (split years, 60-minute threshold, 12-hour cap, LightGBM grid) are in the Student C block
of `config.py`; feature groups are defined once, in `FEATURE_GROUPS` in `src/model_common.py`.
Method and details: `README_STUDENT_C.md`. The outputs of Students A and B are listed in their
own README files.

**Note on the model results.** The model tables and figures in the report and in `outputs/` come from
run `20261211-1158`. Its results are also in `outputs/models/model_results_20261211-1158.sqlite`.
The submitted `dfb.sqlite` was built by a later full run, `20261213-2239`, with a different weather
download, so some model values differ slightly:

| LightGBM on 2025 | Report, `20261211-1158` | Submitted database, `20261213-2239` |
|---|---:|---:|
| AUC | 0.834 | 0.834 |
| Recall | 73.8% | 73.9% |
| Precision in the top 10% | 70.4% | 70.8% |
| Long Echo waits flagged | 0 of 71 | 1 of 71 |

Across all 32 model runs the AUC differs by less than 0.001. The calls, the target and every feature
except the six weather columns are the same in both; the station ids are numbered differently.

| Output (`outputs/tables/`, `outputs/figures/`) | What it shows | Written by |
|---|---|---|
| `split_counts.csv` | calls and long-wait share in train (2016-2023), tuning (2024) and test (2025) | `06_models_evaluation.py` |
| `model_tuning.csv` | the four LightGBM settings compared on 2024 | `06_models_evaluation.py`, `tune()` |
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
| `outputs/models/model_results_20261211-1158.sqlite` | database copy of the results in the report: tables `model_runs`, `predictions` and `model_feature_importance` | copied from `data/dfb.sqlite` |
| table `predictions` | 2025 scores of the baselines and LightGBM, per call | `06_models_evaluation.py` |
