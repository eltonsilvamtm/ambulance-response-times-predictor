# Student A — Data Acquisition, Database Engineering and Statistical Analysis

## 1. Project Overview

**Project:** Ambulance Response Times in Dublin Predictor

**Study period:** 1 January 2016 – 31 December 2025

**Objective:** To establish a reproducible data infrastructure and investigate temporal, operational and contextual factors associated with prolonged ambulance response times in Dublin.

## 2. Student A Contribution

The Student A component includes:

- Open data acquisition and source discovery.
- Data provenance and SHA-256 checksum verification.
- Raw data inventory and schema harmonisation.
- Relational database design and ingestion.
- Database integrity and completeness validation.
- Exploratory data analysis.
- Statistical assessment of missing arrival timestamps.
- Hospital congestion and ambulance response-time analysis.
- Multivariable regression and sensitivity analysis.
- Research reproducibility and technical documentation.

## 3. Data Sources

| Dataset | Provider | Coverage | Records |
|---|---|---|---:|
| Ambulance incidents | Dublin Fire Brigade / Smart Dublin | 2016–2025 | 799,993 |
| Fire incidents | Dublin Fire Brigade / Smart Dublin | 2016–2025, excluding 2024 | 109,724 |
| Hospital trolley statistics | Central Statistics Office, KTA02 | 2016–2025 | 7,306 |
| Historical hourly weather | Open-Meteo, ERA5 | 2016–2025 | 87,672 |

### Source URLs

Dublin Fire Brigade:

https://data.smartdublin.ie/dataset/fire-brigade-and-ambulance

Central Statistics Office:

https://data.cso.ie/table/KTA02

Open-Meteo Historical Weather API:

https://open-meteo.com/en/docs/historical-weather-api

The hospital dataset contains two statistical measures across 3,653 calendar days. The weather dataset contains 87,672 hourly observations.

## 4. Database Architecture

SQLite was selected as the primary relational database because of its portability, lightweight architecture and compatibility with Python and SQLAlchemy.

The database contains five tables:

| Table | Records |
|---|---:|
| source_manifest | 13 |
| raw_ambulance_incidents | 799,993 |
| raw_fire_incidents | 109,724 |
| raw_trolleys | 7,306 |
| raw_weather | 87,672 |
| Total | 1,004,708 |

The database preserves source-level provenance through file identifiers and relational constraints.

The SQL schema is available in `sql/schema.sql`.

The entity-relationship diagram is available in `outputs/figures/raw_database_erd.svg`.

After the full pipeline has run, the same database also holds Student B's cleaned and feature tables (`README_STUDENT_B.md`) and Student C's model tables (`README_STUDENT_C.md`). The five raw tables are never changed by those steps.

## 5. Installation

Python 3.13.15 was used during development and testing.

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The tested environment should be documented using `requirements-lock.txt` and `python_version.txt`.

## 6. Running the Pipeline

Student A's steps run from the group runner `run.py`:

```bash
python run.py --student-a
```

This performs source discovery, data acquisition, validation, database ingestion and statistical analysis. It deletes `data/dfb.sqlite` first, because `src/02_ingest.py` adds rows to the raw tables instead of replacing them. Downloaded files in `data/raw/` are kept. `python run.py` runs these steps followed by the Student B and Student C steps.

The code is in three files, numbered after the team's six stages:

| File | Steps (one function each, run in this order) |
|---|---|
| `src/01_acquire.py` | source discovery, DFB data acquisition, raw data validation, temporal coverage and header mapping, hospital trolley acquisition, hospital trolley preparation, historical weather acquisition |
| `src/02_ingest.py` | database ingestion |
| `src/05_data_analysis.py` | database validation, entity-relationship diagram, exploratory trends, statistical missingness analysis, hospital congestion analysis, adjusted regression and sensitivity |

Each file can also be run on its own, for example `python src/05_data_analysis.py` to repeat the analysis on an existing database.

The pipeline stops at the first step that fails, and writes the seconds per step to `outputs/tables/runtime.csv`.

## 7. Validation Results

The analytical pipeline was successfully executed on 10 December 2026.

- Successful pipeline stages: 6/6.
- Database validation checks: 73/73.
- Failed validation checks: 0.
- Foreign key violations: 0.
- Database size: 254.11 MiB.
- Total analytical pipeline runtime: 22.91 seconds.

Runtime measurements are hardware-dependent.

## 8. Key Research Findings

The preliminary response-time analysis identified 673,317 ambulance records with calculable response times.

- Mean response time: 40.36 minutes.
- Median response time: 21.35 minutes.
- Responses exceeding 60 minutes: 119,599.
- Long-wait prevalence: 17.76%.
- Missing arrival timestamps: 15.83%.

Annual mean response time increased from 21.77 minutes in 2016 to 51.80 minutes in 2025.

The proportion of responses exceeding 60 minutes increased from 4.87% to 25.31%.

### Hospital Congestion

In the operationally adjusted regression specification, 100 additional patients waiting on hospital trolleys on the previous day were associated with:

- A 2.76-minute increase in daily mean ambulance response time.
- A 1.56-percentage-point increase in the daily proportion of responses exceeding 60 minutes.

Positive associations persisted across five response-time filtering scenarios and three HAC lag specifications.

These findings are exploratory and should not be interpreted as causal effects.

## 9. Research Outputs

Statistical tables are stored in `outputs/tables/`.

Research figures are stored in `outputs/figures/`.

Principal outputs include:

- `source_manifest.csv`
- `raw_data_inventory.csv`
- `header_mapping.csv`
- `database_validation_report.csv`
- `database_missingness.csv`
- `missingness_statistical_tests.csv`
- `preliminary_hospital_correlations.csv`
- `preliminary_annual_response.csv`
- `adjusted_regression_results.csv`
- `response_threshold_sensitivity.csv`
- `threshold_regression_sensitivity.csv`
- `hac_sensitivity_results.csv`
- `runtime.csv`

## 10. Known Data and Methodological Limitations

- Arrival timestamps are missing in 15.83% of ambulance incident records.
- Fire incident data for 2024 were unavailable in the selected source catalogue.
- The CD field is unavailable in the 2020–2022 ambulance source.
- Snow depth is unavailable in the retrieved weather dataset.
- Hospital trolley statistics represent national rather than Dublin-specific hospital congestion.
- Historical weather data represent retrospective gridded estimates.
- Response-time reconstruction assumes that negative clock differences may represent midnight crossings.
- Missingness and temporal changes in data collection may affect representativeness.
- Observational regression results do not establish causality.
- Historical data availability must be distinguished from real-time feature availability to prevent data leakage.
- Full execution from a fresh project directory remains to be independently tested.

## 11. Integration with the Group Project

The raw database provides the foundation for subsequent data cleaning, feature engineering and machine learning.

Student A's preliminary statistical analysis is separate from the final predictive modelling pipeline.

The final response-time definitions, cleaning rules and feature availability are set by the Student B cleaning and feature steps (`README_STUDENT_B.md`), which read the raw tables described here.

The group-level `run.py` runs Student A's steps first (`python run.py --student-a` runs them on their own).

## 12. Reproducibility Statement

Source metadata, checksums, database validation reports, statistical outputs and runtime measurements are retained to support research transparency.

Raw datasets, local databases and virtual environments are excluded from version control.

The analytical pipeline has been successfully rerun using the existing local database. End-to-end reproducibility from a fresh environment remains subject to source availability, dependency compatibility and integration testing.