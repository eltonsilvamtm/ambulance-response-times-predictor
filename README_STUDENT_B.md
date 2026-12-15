# Student B: cleaning and features

This part takes the raw tables that Student A's ingestion step stores in `data/dfb.sqlite`,
cleans them, and builds the feature table that Student C's models read. It never changes the
raw tables.

| | |
|---|---|
| Input | the five raw tables in `data/dfb.sqlite` (Student A) |
| Output | six cleaned tables and `incident_features`, in the same database |
| Evidence | `outputs/tables/`: 19 `dq_*.csv` files, `row_counts_by_stage.csv`, `leakage_checks.csv`, `feature_coverage.csv`; `outputs/figures/`: 4 PNG files |
| Run time | under a minute (48 s on the test machine) |

## 1. Set up and run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact versions used: requirements-lock.txt
python run.py                      # whole project
python run.py --student-b          # Student B steps only, on a database that holds the raw tables
python -m pytest tests             # includes the ten midnight-rule tests, no database needed
```

`--student-b` stops if `data/dfb.sqlite` does not exist. Run `python run.py --student-a` first to
download the files and build the raw tables. Student B's tables are dropped and rebuilt on every run.

| Step | Script | What it does |
|---|---|---|
| Tests | `tests/test_rollover.py` | Ten hand-built cases for the midnight rule |
| Clean | `src/03_clean.py` | Station and priority mapping, full timestamps, time zone, durations, quality flags; writes the cleaned tables and the `dq_*.csv` evidence |
| Features | `src/04_features.py` | One feature row per ambulance call; runs the leakage checks every time |
| Figures | `src/figures_data_quality.py` | Draws the four figures from the output tables |

Each step can also be run on its own, for example `python src/04_features.py`.

Settings (date range, time zone, weather variables, the 6-hour midnight threshold, queue windows
and caps, the hour from which a day's trolley count is known) are in the Student B block of
`config.py`. Database and output helpers are in `src/common.py`.

## 2. Input

The raw tables built by `src/02_ingest.py`. Every value is kept as published.

| Table | Rows | Content |
|---|---:|---|
| `source_manifest` | 13 | One row per source file: URL, hash, row count |
| `raw_ambulance_incidents` | 799,993 | DFB ambulance calls, 2016–2025: date, station, priority, eight times of day |
| `raw_fire_incidents` | 109,724 | DFB fire and rescue incidents, same layout (no 2024 file) |
| `raw_trolleys` | 7,306 | CSO table KTA02: two daily trolley measures |
| `raw_weather` | 87,672 | Open-Meteo hourly weather for Dublin, in UTC |

`03_clean.py` renames five raw columns to the names it uses (`source_id`, `incident_date`,
`station_name`, `criticality`, `description`). It reads trolley days written as `2016M01D01`
and weather hours written as `timestamp_utc` with a `Z`. There is no published station list in
this project, so the 14 stations are taken from the station names in the incident files, and
the `stations` table has no coordinates.

## 3. Method

* **Stations:** the suffix "Fire Station" is removed and each name is matched to one of 14
  stations (`station_aliases`). "Rathfarnharm" is corrected to "Rathfarnham". Station ids follow
  alphabetical order. The 9 ambulance calls with station "Null" are kept and flagged.
* **Priorities:** each published code is mapped to Omega, Alpha, Bravo, Charlie, Delta or Echo
  (`priority_codes`). The 220 ambulance calls with no priority are kept as unknown.
* **Full timestamps:** each call has a date and eight times of day, one per stage (call received,
  dispatched, mobile, at scene, left scene, at hospital, available and closed).
  The stages run in order, so a time of day earlier than the stage before means either the call
  crossed midnight or the stamp was recorded out of order. A step back of 6 hours or more is read
  as a midnight crossing and moves the date on by one day; a smaller step back is kept and
  flagged as out of order (`dq_backward_steps.csv`, `fig05_backward_steps.png`).
* **Time zone:** the stamps are Irish local time. They are converted to UTC so durations are right
  across the daylight-saving changes. When the clocks go back, the hour 01:00–01:59 happens twice,
  and on those Sundays it holds 19.6 calls on average against 10.89 on an ordinary Sunday. When the
  clocks go forward it holds none (`dq_dst_check.csv`).
* **Durations:** `wait_min` (call received to arrival at scene), `dispatch_delay_min` and
  `hospital_min`. A call is usable for the wait target if it has an arrival time, the arrival is
  after the call, and the wait is at most 12 hours.
* **Calendar and weather:** one row per day with weekday, Irish public holidays and the two trolley
  measures (`calendar`); typed hourly weather with a 3-hour rain total (`weather_hourly`).
* **Features:** a feature may use only what was known when the call was received. 33 features in
  seven groups:

  | Group | Features |
  |---|---|
  | priority, station | the call's priority and station |
  | time and calendar (7) | hour, minute of day, weekday, weekend, month, day of year, public holiday |
  | live queue (13) | calls waiting (all, at the station, of the same or higher priority, for 3 to 12 hours), their mean age, calls in the last hour and 3 hours, incidents in progress, recent dispatch delays and waits |
  | fire load (3) | fire incidents open (all and at the station), fire calls in the last hour |
  | weather (6) | temperature, rain, 3-hour rain, snowfall, wind speed, wind gusts |
  | trolleys (2) | the latest trolley count known at the call, and its 30-day average |

  A day's trolley count is only used from 12:00 that day, and the queue counts only use events
  stamped before the call.
* **Leakage checks:** four checks run every time `04_features.py` runs, plus a check that no feature
  column comes from the call's own dispatch or arrival. All found 0 mismatches:

  | Check | Calls tested | Mismatches |
  |---|---:|---:|
  | brute-force recount of the live-queue features | 300 | 0 |
  | truncation test: hide every event at or after the call and recompute (ambulance queue) | 100 | 0 |
  | truncation test (fire-load features) | 100 | 0 |
  | independent SQL query (`sql/live_queue_check.sql`) | 150 | 0 |
  | no feature column taken from the call's own dispatch or arrival | 799,993 | 0 |

## 4. What Student B builds

| Table | Rows | Content |
|---|---:|---|
| `stations` | 14 | Station id, name, published spelling |
| `station_aliases` | 15 | Every station spelling found (including "Null"), and how it was matched |
| `priority_codes` | 7 | Every priority code found (including empty), mapped to six levels |
| `calendar` | 3,653 | One row per day: weekday, public holiday, trolley counts |
| `weather_hourly` | 87,672 | Typed hourly weather with a 3-hour rain total |
| `incidents` | 909,717 | Cleaned ambulance and fire incidents, 2016–2025, with full timestamps, durations and quality flags |
| `incident_features` | 799,993 | One row per ambulance call, joined to `incidents` on `incident_id` |

The layout of `stations`, `incidents` and `incident_features` is in `sql/schema_input.sql`.

From raw rows to the wait target (`row_counts_by_stage.csv`):

| Stage | Rows |
|---|---:|
| ambulance calls, 2016–2025 | 799,993 |
| no arrival time (excluded from the wait target) | 126,676 |
| arrival before the call after the rebuild (excluded) | 37 |
| wait over 12 hours (excluded as a recording error) | 68 |
| **ambulance calls usable for the wait target** | **673,212** |

Feature coverage (`feature_coverage.csv`): every call matched an hour of weather; 146 calls on the
first day of the trolley series have no trolley count; the 81,435 calls of 2024 have no fire-load
features, because no fire file was published for 2024. These values are left empty, not filled
with zero.

## 5. Evidence files

| File | What it shows |
|---|---|
| `row_counts_by_stage.csv` | Rows at each stage, from raw rows to calls usable for the wait target |
| `dq_station_variants.csv`, `dq_priority_variants.csv` | Station and priority spellings, and how each was mapped |
| `dq_id_reuse.csv`, `dq_id_restart_by_year.csv`, `dq_duplicates.csv` | Source ids reused across files, ids restarting each year, exact duplicate rows |
| `dq_missing_stamps_count_by_year.csv`, `dq_missing_stamps_share_by_year.csv` | Missing stamps by stage and year |
| `dq_backward_steps.csv`, `dq_rollover_by_year.csv`, `dq_out_of_order_by_stage.csv` | Backward steps, midnight crossings, out-of-order stamps |
| `dq_negative_durations.csv`, `dq_long_durations_by_year.csv` | Negative and very long durations |
| `dq_dst_check.csv` | Calls in the 01:00 hour on daylight-saving Sundays |
| `dq_arrival_status_by_year.csv`, `dq_missing_arrival_by_priority.csv`, `dq_missing_arrival_share_by_priority_year.csv` | Calls with no arrival time |
| `dq_coverage_by_year.csv`, `dq_trolley_coverage.csv`, `dq_weather_coverage.csv` | Years and hours covered by each source |
| `leakage_checks.csv` | The leakage checks and their mismatch counts |
| `feature_coverage.csv` | Feature rows, and how many lack weather, trolley or fire-load values |

| Figure (`outputs/figures/`) | Content |
|---|---|
| `fig04_missing_stamps.png` | Share of ambulance calls with no stamp, by stage and year |
| `fig05_backward_steps.png` | Backward steps in the time-of-day stamps: two separate groups |
| `fig1_backward_steps.png` | The same evidence at report column width (report Fig. 1) |
| `fig2_pipeline.png` | Processing-flow diagram of the whole project (report Fig. 2) |

## 6. Things to know

* The ambulance and fire data used here start in 2016. The full team build also loaded the
  2012–2015 files, so its raw tables are larger, but the cleaned tables for 2016–2025 and every
  data-quality and leakage table are the same.
* The station ids here are in alphabetical order and differ from the ids in the team build,
  where they came from the published station list.
* Midnight crossings are inferred from the times of day, which repeat every 24 hours. A gap of a
  day or more between two stages cannot be seen in the stamps, which is one reason waits over
  12 hours are excluded as recording errors.
