"""Step 3. Build reference tables and the cleaned `incidents` table.

Reads only the raw tables. Detects and counts each data-quality problem and
writes the counts to outputs/tables/dq_*.csv.

Rebuilding full timestamps (the midnight rule). The published files give one
date per incident (the date the call was received) and eight times of day. An
incident that runs past midnight therefore appears to go backwards. The rule
used by rebuild_offsets():

* walk through the stages in order (TOC, ORD, MOB, IA, LS, AH, MAV, CD),
  skipping missing ones, and keep the latest time seen so far;
* if a stage is earlier than that latest time by `min_backstep_hours` or
  more, it is on the next day (one "rollover");
* if it is earlier by less than that, the two stamps were recorded out of
  order: no day is added and the stage is flagged.

tests/test_rollover.py holds the unit tests for this rule.
"""
import re

import holidays
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sqlalchemy import inspect

from common import (PRIORITY, STAMP_COLS, banner, check_passed, config, create_schema,
                    drop_tables, finish, get_engine, log, read_sql, require_tables, save_table,
                    section, write_table)

TABLES = ["stations", "station_aliases", "priority_codes", "calendar", "weather_hourly",
          "incidents"]
STAMPS = ["toc", "ord", "mob", "ia", "ls", "ah", "mav", "cd"]
DAY = 86400.0   # seconds in a day
# Spellings that cannot be matched by text similarity. "Tara Street" is the
# station at DFB headquarters (Townsend St / Tara St), listed as "HQ".
MANUAL_STATION = {"tarast": 10, "tarastreet": 10, "hq": 10}
# Column names of Student A's raw tables, renamed on reading to the names this
# script uses. A table that already uses the script's names is left unchanged.
RAW_COLUMN_NAMES = {"source_id": "src_id", "incident_date": "date_raw",
                    "station_name": "station_raw", "criticality": "priority_raw",
                    "description": "description_raw"}
# Used only when the database has no raw_stations table and the station list is
# taken from the incident files. "Rathfarnharm" is a misspelling in the files;
# Tara Street is the station at DFB headquarters.
STATION_DISPLAY_NAMES = {"Rathfarnharm": "Rathfarnham", "Tara Street": "Tara Street (HQ)"}


# ------------------------------------------------------------ timestamps
def parse_time_of_day(values) -> np.ndarray:
    """Convert "HH:MM:SS" strings to seconds after midnight.

    Args:
        values: list of strings (or None) as published.

    Returns:
        Array of floats: seconds after midnight; NaN for an empty or missing
        value; -1 for anything that is not a valid HH:MM:SS time.
    """
    out = np.full(len(values), np.nan)
    for position, text in enumerate(values):
        if not isinstance(text, str):
            continue
        text = text.strip()
        if not text:
            continue
        if len(text) == 8 and text[2] == ":" and text[5] == ":" and text.replace(":", "").isdigit():
            hours, minutes, seconds = int(text[:2]), int(text[3:5]), int(text[6:])
            out[position] = (hours * 3600 + minutes * 60 + seconds
                             if (hours < 24 and minutes < 60 and seconds < 60) else -1)
        else:
            out[position] = -1
    return out


def rebuild_offsets(stage_seconds: np.ndarray, min_backstep_hours: float = 6.0):
    """Rebuild a continuous timeline from times of day (the midnight rule).

    Walks through the stages in order, keeping the latest time seen so far. A
    stage earlier than that by min_backstep_hours or more is on the next day
    (a rollover). A smaller backward step means the stamps were recorded out of
    order: no day is added and the stage is flagged.

    Args:
        stage_seconds: array (n_calls, n_stages) of seconds after midnight per
            stage, NaN where missing. Column 0 is the time the call was received
            and must be present.
        min_backstep_hours: threshold for a rollover.

    Returns:
        (abs_secs, n_rollovers, out_of_order):
        abs_secs      (n_calls, n_stages) seconds after midnight of the incident
                      date; can exceed 86400.
        n_rollovers   (n_calls,) number of midnights crossed.
        out_of_order  (n_calls, n_stages) True where a stage is earlier than an
                      earlier stage.

    Raises:
        ValueError: if any call has no received time.
    """
    stage_seconds = np.asarray(stage_seconds, dtype=float)
    n_calls, n_stages = stage_seconds.shape
    if np.isnan(stage_seconds[:, 0]).any():
        raise ValueError("the first stage (call received) must not be missing")
    backstep_secs = min_backstep_hours * 3600.0
    abs_secs = np.full((n_calls, n_stages), np.nan)
    out_of_order = np.zeros((n_calls, n_stages), dtype=bool)
    offset = np.zeros(n_calls)
    abs_secs[:, 0] = stage_seconds[:, 0]
    latest = stage_seconds[:, 0].copy()
    for stage in range(1, n_stages):
        current = stage_seconds[:, stage]
        present = ~np.isnan(current)
        candidate = current + offset * DAY
        rolled = present & (candidate <= latest - backstep_secs)
        offset = offset + rolled
        candidate = np.where(rolled, candidate + DAY, candidate)
        out_of_order[:, stage] = present & (candidate < latest)
        abs_secs[:, stage] = np.where(present, candidate, np.nan)
        latest = np.where(present, np.maximum(latest, candidate), latest)
    return abs_secs, offset.astype(int), out_of_order


# ------------------------------------------------------------ spellings
def count_spellings(rows, column):
    """Count how often each spelling of a published value occurs.

    Args:
        rows: raw incident rows, with the given column and an in_scope flag.
        column: name of the published column (station_raw or priority_raw).

    Returns:
        DataFrame with one row per spelling: the spelling, n_rows (all years)
        and in_scope_rows (years in config.YEARS).
    """
    return rows.groupby(column).agg(n_rows=("in_scope", "size"),
                                    in_scope_rows=("in_scope", "sum")).reset_index()


def norm_station(name: str) -> str:
    """Reduce a station name to a comparison key.

    Lower-cases the name, removes the words "fire station" and drops everything
    that is not a letter or digit, so "Tara St." and "tara st" give the same key.

    Args:
        name: station name as published.

    Returns:
        The normalised key (str).
    """
    name = name.lower().replace("fire station", "")
    return re.sub(r"[^a-z0-9]", "", name)


# ------------------------------------------------------------ reference
def stations_from_incidents(raw):
    """Build the station list from the station names in the incident files.

    Used when the database has no raw_stations table. Every name used by an
    in-scope row, other than an empty value or "Null", becomes one station.
    Station ids follow the alphabetical order of the display names; there are
    no coordinates.

    Args:
        raw: all raw incident rows, with columns station_raw and in_scope.

    Returns:
        (stations, station_by_key): the station table as a DataFrame, and a dict
        from normalised name (see norm_station) to station id.
    """
    names = raw.loc[raw.in_scope, "station_raw"].dropna().str.strip()
    names = names[(names != "") & (names.str.lower() != "null")].unique()
    display = {}
    for name in names:
        short = re.sub(r"\s*fire station\s*$", "", name, flags=re.IGNORECASE).strip()
        display[norm_station(name)] = STATION_DISPLAY_NAMES.get(short, short)
    ordered = sorted(display.items(), key=lambda item: item[1])
    station_by_key = {key: station_id for station_id, (key, _) in enumerate(ordered, start=1)}
    stations = pd.DataFrame({"station_id": list(station_by_key.values()),
                             "station_name": [name for _, name in ordered],
                             "latitude": np.nan, "longitude": np.nan})
    return stations, station_by_key


def build_stations(engine, raw):
    """Build the station list and map every station spelling to a station.

    The station list comes from the raw_stations table when the database has
    one, and otherwise from the station names in the incident files (see
    stations_from_incidents). Each spelling found in the incident files is
    matched in three steps: exact match on the normalised key, then the manual
    alias list, then text similarity of 85 or more out of 100. Anything else is
    left unmatched.

    Args:
        engine: SQLAlchemy engine for the project database.
        raw: all raw incident rows, with columns station_raw and in_scope.

    Returns:
        (alias, stations): the spelling-to-station table and the station table,
        both as DataFrames.

    Writes:
        Tables stations and station_aliases; outputs/tables/dq_station_variants.csv.
    """
    if inspect(engine).has_table("raw_stations"):
        raw_stations = read_sql("SELECT * FROM raw_stations", engine)
        stations = pd.DataFrame({"station_id": raw_stations.station_id.astype(int),
                                 "station_name": raw_stations.station_name.str.strip(),
                                 "latitude": raw_stations.latitude.astype(float),
                                 "longitude": raw_stations.longitude.astype(float)})
        stations.loc[stations.station_id == 10, "station_name"] = "Tara Street (HQ)"
        station_by_key = {norm_station(name): station_id
                          for station_id, name in zip(stations.station_id, raw_stations.station_name)}
    else:
        stations, station_by_key = stations_from_incidents(raw)
    counts = count_spellings(raw, "station_raw")
    rows = []
    for spelling in counts.itertuples():
        key = norm_station(spelling.station_raw)
        station_id, match_method = None, "unmatched"
        if key in station_by_key:
            station_id, match_method = station_by_key[key], "exact after removing 'Fire Station'"
        elif key in MANUAL_STATION:
            station_id, match_method = MANUAL_STATION[key], "manual alias"
        elif key and key != "null":
            best = max(station_by_key, key=lambda candidate: fuzz.ratio(key, candidate))
            if fuzz.ratio(key, best) >= 85:
                station_id, match_method = (station_by_key[best],
                                            f"similar spelling ({fuzz.ratio(key, best):.0f}/100)")
        rows.append({"raw_name": spelling.station_raw, "station_id": station_id,
                     "match_method": match_method, "n_rows": spelling.n_rows,
                     "in_scope_rows": int(spelling.in_scope_rows)})
    alias = pd.DataFrame(rows)
    alias["station_id"] = alias.station_id.astype("Int64")
    spellings_by_station = (alias.dropna(subset=["station_id"]).groupby("station_id")
                            .raw_name.agg(" ; ".join))
    stations["spellings"] = stations.station_id.map(spellings_by_station)
    write_table(engine, stations, "stations")
    write_table(engine, alias, "station_aliases")
    variants = alias.merge(stations[["station_id", "station_name"]], on="station_id", how="left")
    save_table(variants.sort_values(["station_id", "raw_name"]), "dq_station_variants.csv")
    return alias, stations


def build_priorities(engine, ambulance_rows):
    """Map every priority spelling to one of six priority codes.

    Accepts both letters ("D") and words ("Delta"). Unrecognised values such as
    "Null" get no code and are flagged later as unknown.

    Args:
        engine: SQLAlchemy engine for the project database.
        ambulance_rows: raw ambulance rows, with columns priority_raw and in_scope.

    Returns:
        DataFrame with one row per spelling: code, name, urgency rank and counts.

    Writes:
        Table priority_codes; outputs/tables/dq_priority_variants.csv.
    """
    counts = count_spellings(ambulance_rows, "priority_raw")
    code_by_name = {details[0].upper(): code for code, details in PRIORITY.items()}
    rows = []
    for spelling in counts.itertuples():
        key = spelling.priority_raw.strip().upper()
        code = key if key in PRIORITY else code_by_name.get(key)
        rows.append({"raw_code": spelling.priority_raw, "priority": code,
                     "priority_name": PRIORITY[code][0] if code else None,
                     "priority_rank": PRIORITY[code][1] if code else None,
                     "n_rows": spelling.n_rows, "in_scope_rows": int(spelling.in_scope_rows)})
    priority_codes = pd.DataFrame(rows)
    priority_codes["priority_rank"] = priority_codes.priority_rank.astype("Int64")
    write_table(engine, priority_codes, "priority_codes")
    save_table(priority_codes.sort_values("n_rows", ascending=False), "dq_priority_variants.csv")
    return priority_codes


def build_calendar(engine):
    """Build one row per day with calendar facts and trolley counts.

    Covers every day from config.START_DATE to config.END_DATE: weekday, weekend
    flag, Irish public holidays, the 8 am hospital trolley count and its 30-day
    average (CSO table KTA02).

    Args:
        engine: SQLAlchemy engine for the project database.

    Returns:
        The calendar as a DataFrame, with date as a timestamp column.

    Writes:
        Table calendar; outputs/tables/dq_trolley_coverage.csv.
    """
    trolleys = read_sql("SELECT statistic, day_label, value FROM raw_trolleys", engine)
    # "2016 January 01" (label) or "2016M01D01" (CSO day code), depending on the ingest step
    label_format = "%YM%mD%d" if trolleys.day_label.str.match(r"^\d{4}M\d{2}D\d{2}$").all() else "%Y %B %d"
    trolleys["date"] = pd.to_datetime(trolleys.day_label, format=label_format)
    assert trolleys.date.notna().all(), "a trolley day label failed to parse"
    trolleys_by_day = trolleys.pivot(index="date", columns="statistic", values="value")
    days = pd.date_range(config.START_DATE, config.END_DATE, freq="D")
    irish_holidays = holidays.country_holidays("IE", years=config.YEARS)
    calendar = pd.DataFrame({"date": days})
    calendar["year"], calendar["month"], calendar["weekday"] = days.year, days.month, days.day_of_week
    calendar["is_weekend"] = (calendar.weekday >= 5).astype(int)
    calendar["holiday_name"] = [irish_holidays.get(day.date()) for day in days]
    calendar["is_public_holiday"] = calendar.holiday_name.notna().astype(int)
    calendar["trolleys_8am"] = trolleys_by_day["KTA02C01"].reindex(days).to_numpy()
    calendar["trolleys_30d_avg"] = trolleys_by_day["KTA02C02"].reindex(days).to_numpy()
    gaps = pd.DataFrame([{"days_expected": len(days),
                          "days_with_count": int(calendar.trolleys_8am.notna().sum()),
                          "days_missing": int(calendar.trolleys_8am.isna().sum()),
                          "first_day": str(trolleys.date.min().date()),
                          "last_day": str(trolleys.date.max().date()),
                          "min_count": float(calendar.trolleys_8am.min()),
                          "max_count": float(calendar.trolleys_8am.max()),
                          "public_holidays_in_calendar": int(calendar.is_public_holiday.sum())}])
    save_table(gaps, "dq_trolley_coverage.csv")
    out = calendar.copy()
    out["date"] = out.date.dt.date
    write_table(engine, out[["date", "year", "month", "weekday", "is_weekend", "is_public_holiday",
                             "holiday_name", "trolleys_8am", "trolleys_30d_avg"]], "calendar")
    return calendar


def build_weather(engine):
    """Turn the raw hourly weather into a typed table.

    Parses the hour (UTC; the column may be called hour_utc or timestamp_utc),
    checks that no hour is missing or repeated, and adds the rain total over the
    last three hours.

    Args:
        engine: SQLAlchemy engine for the project database.

    Returns:
        None. Raises AssertionError if an hour is missing or repeated.

    Writes:
        Table weather_hourly; outputs/tables/dq_weather_coverage.csv.
    """
    weather = read_sql("SELECT * FROM raw_weather", engine)
    weather = weather.rename(columns={"timestamp_utc": "hour_utc"}).drop(columns=["source_file"],
                                                                       errors="ignore")
    weather["hour_utc"] = pd.to_datetime(weather.hour_utc, utc=True).dt.tz_localize(None)
    weather = weather.sort_values("hour_utc").reset_index(drop=True)
    all_hours = pd.date_range(weather.hour_utc.min(), weather.hour_utc.max(), freq="h")
    assert len(all_hours) == len(weather) and weather.hour_utc.is_unique, \
        "weather has missing or repeated hours"
    weather["precipitation_3h"] = weather.precipitation.rolling(3, min_periods=1).sum()
    write_table(engine, weather, "weather_hourly")
    save_table(pd.DataFrame([{"hours": len(weather), "first_hour_utc": str(weather.hour_utc.min()),
                              "last_hour_utc": str(weather.hour_utc.max()),
                              "missing_values": int(weather[config.WEATHER_VARS].isna().sum().sum())}]),
               "dq_weather_coverage.csv")


# ------------------------------------------------------------ incidents
def load_raw(engine):
    """Read the raw ambulance and fire rows into one DataFrame.

    Renames Student A's column names to the ones this script uses (see
    RAW_COLUMN_NAMES), adds the service label, parses the date (day/month/year;
    only the first ten characters, because the 2012 file appends a time), the
    year, and an in_scope flag for the years in config.YEARS.

    Args:
        engine: SQLAlchemy engine for the project database.

    Returns:
        DataFrame of all raw incident rows. Raises AssertionError if any date
        fails to parse.
    """
    ambulance = read_sql("SELECT * FROM raw_ambulance_incidents", engine).rename(columns=RAW_COLUMN_NAMES)
    ambulance["service"] = "ambulance"
    fire = read_sql("SELECT * FROM raw_fire_incidents", engine).rename(columns=RAW_COLUMN_NAMES)
    fire["service"] = "fire"
    raw = pd.concat([ambulance, fire.rename(columns={"description_raw": "category"})], ignore_index=True)
    # dd/mm/yyyy, parsed explicitly. The 2012 file appends a time to the date.
    raw["date"] = pd.to_datetime(raw.date_raw.str.slice(0, 10), format="%d/%m/%Y", errors="coerce")
    n_unparsed = int(raw.date.isna().sum())
    assert n_unparsed == 0, f"{n_unparsed} dates failed to parse"
    raw["year"] = raw.date.dt.year
    raw["in_scope"] = raw.year.between(config.YEARS[0], config.YEARS[-1])
    return raw


def main():
    """Run the cleaning step from start to finish.

    Rebuilds the reference tables, then the incidents table: new surrogate key,
    duplicate count, station and priority mapping, full timestamps rebuilt from
    times of day (midnight rule), durations, local time to UTC, daylight-saving
    check, arrival status and the wait_usable flag. No row is deleted; problems
    are flagged and counted.

    Args:
        None. Settings come from config.

    Returns:
        None. Raises AssertionError if a safeguard fails (unparseable stamp,
        missing received time, negative duration, unflagged stage before the call).

    Writes:
        Tables stations, station_aliases, priority_codes, calendar, weather_hourly
        and incidents; outputs/tables/row_counts_by_stage.csv and the dq_*.csv
        evidence files.
    """
    banner("STUDENT B - DATA CLEANING")
    engine = get_engine()

    section(1, "raw tables")
    require_tables(engine, ["raw_ambulance_incidents", "raw_fire_incidents", "raw_trolleys", "raw_weather"],
                   "The raw tables are built by Student A's steps. Run python run.py --student-a first.")
    drop_tables(engine, TABLES)
    create_schema(engine)
    raw = load_raw(engine)
    log(f"Raw rows: {len(raw)}")
    log(f"Ambulance rows: {int((raw.service == 'ambulance').sum())}")
    log(f"Fire rows: {int((raw.service == 'fire').sum())}")
    log(f"In scope {config.YEARS[0]}-{config.YEARS[-1]}: {int(raw.in_scope.sum())}")

    # A file is either wholly in scope or wholly out of it.
    per_file = raw.groupby("source_file").in_scope.agg(["min", "max"])
    assert (per_file["min"] == per_file["max"]).all(), "a file straddles the scope boundary"
    check_passed("Every source file is wholly in or out of scope")

    section(2, "reference tables")
    calendar = build_calendar(engine)
    build_weather(engine)
    alias, stations = build_stations(engine, raw)
    priority_codes = build_priorities(engine, raw[raw.service == "ambulance"])

    df = raw[raw.in_scope].copy().reset_index(drop=True)
    df = df.sort_values(["service", "source_file", "row_number"]).reset_index(drop=True)
    df["incident_id"] = np.arange(1, len(df) + 1)      # surrogate key

    # ---- IDs: restart each year / each file, so they cannot be a key
    section(3, "source ids and duplicates")
    rows_with_id = df[df.src_id.notna()]
    by_file = rows_with_id.groupby(["service", "source_file"]).agg(
        rows=("src_id", "size"), distinct_ids=("src_id", "nunique"),
        min_id=("src_id", lambda src_ids: src_ids.astype(int).min()),
        max_id=("src_id", lambda src_ids: src_ids.astype(int).max())).reset_index()
    by_file["ids_repeated_within_file"] = by_file.rows - by_file.distinct_ids
    for service in ("ambulance", "fire"):
        service_rows = rows_with_id[rows_with_id.service == service]
        files_per_id = service_rows.groupby("src_id").source_file.nunique()
        by_file.loc[by_file.service == service, "ids_also_in_another_file"] = [
            int((files_per_id.reindex(service_rows[service_rows.source_file == source_file]
                                      .src_id.unique()) > 1).sum())
            for source_file in by_file[by_file.service == service].source_file]
    first_id_by_year = rows_with_id.groupby(["service", "source_file", "year"]).src_id.agg(
        lambda src_ids: src_ids.astype(int).min()).rename("first_id_in_year").reset_index()
    by_file["ids_also_in_another_file"] = by_file.ids_also_in_another_file.astype(int)
    save_table(by_file, "dq_id_reuse.csv")
    save_table(first_id_by_year, "dq_id_restart_by_year.csv")

    # ---- exact duplicate rows (same file, every published field equal except ID)
    dup_cols = ["service", "source_file", "date_raw", "station_raw", "priority_raw", "category"] + STAMPS
    df["dup"] = df.duplicated(dup_cols, keep="first")
    save_table(df.groupby(["service", "year"]).dup.sum().rename("exact_duplicate_rows").reset_index(),
               "dq_duplicates.csv")
    log(f"Source ids repeated within a file: {int(by_file.ids_repeated_within_file.sum())}")
    log(f"Exact duplicate rows: {int(df.dup.sum())}")

    # ---- station and priority mapping
    df["station_id"] = df.station_raw.map(alias.set_index("raw_name").station_id).astype("Int64")
    df["flag_station_unmatched"] = df.station_id.isna().astype(int)
    df["priority"] = df.priority_raw.map(priority_codes.set_index("raw_code").priority)
    df.loc[df.service == "fire", "priority"] = None
    df["flag_priority_unknown"] = ((df.service == "ambulance") & df.priority.isna()).astype(int)
    section(4, "station and priority mapping")
    log(f"Stations: {len(stations)}; spellings found: {len(alias)}")
    log(f"Priority codes found: {len(priority_codes)}")
    log(f"Ambulance calls with no station match (kept, flagged): {int(df.flag_station_unmatched.sum())}")
    log(f"Ambulance calls with unknown priority (kept, flagged): {int(df.flag_priority_unknown.sum())}")

    # ---- parse the eight times of day
    section(5, "times of day")
    stage_seconds = np.column_stack([parse_time_of_day(df[stamp].tolist()) for stamp in STAMPS])
    n_bad_format = int((stage_seconds == -1).sum())
    assert n_bad_format == 0, f"{n_bad_format} time stamps are not HH:MM:SS"
    check_passed("Every time stamp is HH:MM:SS")
    assert not np.isnan(stage_seconds[:, 0]).any(), "a call has no received time"
    check_passed("Every incident has a received time")
    missing = pd.DataFrame(np.isnan(stage_seconds), columns=STAMPS)
    missing["service"], missing["year"] = df.service.to_numpy(), df.year.to_numpy()
    published = df.groupby(["service", "year"])[STAMPS].agg(lambda stamps: stamps.notna().any())
    share = missing.groupby(["service", "year"])[STAMPS].mean().round(4)
    missing_count = missing.groupby(["service", "year"])[STAMPS].sum()
    total_rows = missing.groupby(["service", "year"]).size().rename("rows")
    share = share.where(published)      # blank = column not published at all that year
    save_table(pd.concat([total_rows, share], axis=1).reset_index(), "dq_missing_stamps_share_by_year.csv")
    save_table(pd.concat([total_rows, missing_count], axis=1).reset_index(),
               "dq_missing_stamps_count_by_year.csv")

    # ---- how far "backwards" does each stage go? (evidence for the rollover rule)
    bins = [0, 0.05, 0.5, 2, 6, 12, 18, 22, 23, 24]
    labels = ["<3 min", "3-30 min", "30 min-2 h", "2-6 h", "6-12 h", "12-18 h", "18-22 h",
              "22-23 h", "23-24 h"]
    is_ambulance = (df.service == "ambulance").to_numpy()
    rows = []
    latest = stage_seconds[:, 0].copy()
    for stage in range(1, 8):
        current = stage_seconds[:, stage]
        present = ~np.isnan(current)
        backstep = np.where(present, (latest % 86400) - current, np.nan)
        stepped_back = present & (backstep > 0) & is_ambulance
        backstep_counts = np.histogram(backstep[stepped_back] / 3600, bins=bins)[0]
        rows.append({"stage": STAMPS[stage].upper(),
                     "stamps_present": int((present & is_ambulance).sum()),
                     "earlier_than_previous_stage": int(stepped_back.sum()),
                     **dict(zip(labels, backstep_counts.tolist()))})
        latest = np.where(present, current, latest)
    save_table(pd.DataFrame(rows), "dq_backward_steps.csv")

    # ---- rebuild full timestamps
    section(6, "full timestamps (midnight rule)")
    abs_secs, n_rollovers, out_of_order = rebuild_offsets(stage_seconds, config.ROLLOVER_MIN_BACKSTEP_HOURS)
    df["n_rollovers"] = n_rollovers
    df["flag_multi_rollover"] = (n_rollovers > 1).astype(int)
    df["flag_out_of_order"] = out_of_order.any(axis=1).astype(int)
    day_start = df.date.to_numpy().astype("datetime64[s]")
    for stage, column in enumerate(STAMP_COLS):
        stage_abs_secs = abs_secs[:, stage]
        timestamps = day_start + np.where(np.isnan(stage_abs_secs), 0,
                                          stage_abs_secs).astype("timedelta64[s]")
        df[column] = pd.Series(timestamps).where(~np.isnan(stage_abs_secs)).to_numpy()
    rollovers = df.groupby(["service", "year"]).agg(
        rows=("n_rollovers", "size"),
        crosses_midnight_once=("n_rollovers", lambda counts: int((counts == 1).sum())),
        crosses_midnight_more_than_once=("flag_multi_rollover", "sum"),
        has_out_of_order_stage=("flag_out_of_order", "sum")).reset_index()
    save_table(rollovers, "dq_rollover_by_year.csv")
    out_of_order_by_stage = pd.DataFrame(out_of_order[:, 1:], columns=[stamp.upper() for stamp in STAMPS[1:]])
    out_of_order_by_stage["service"] = df.service.to_numpy()
    save_table(out_of_order_by_stage.groupby("service").sum().reset_index(), "dq_out_of_order_by_stage.csv")
    log(f"Midnight threshold: a step back of {config.ROLLOVER_MIN_BACKSTEP_HOURS:g} hours or more")
    log(f"Incidents crossing midnight once: {int((n_rollovers == 1).sum())}")
    log(f"Incidents crossing midnight more than once: {int(df.flag_multi_rollover.sum())}")
    log(f"Incidents with a stage recorded out of order (flagged): {int(df.flag_out_of_order.sum())}")

    # ---- durations (minutes). Negative values can only come from out-of-order stamps.
    section(7, "durations")
    def dur(start_stage, end_stage):
        """Minutes between two stages, from the rebuilt timeline.

        Args:
            start_stage: name of the earlier stage (for example "toc").
            end_stage: name of the later stage (for example "ia").

        Returns:
            Array of minutes, one per incident; NaN where either stamp is missing.
            Can be negative when the stamps were recorded out of order.
        """
        minutes = (abs_secs[:, STAMPS.index(end_stage)] - abs_secs[:, STAMPS.index(start_stage)]) / 60.0
        return minutes
    raw_durations = {"dispatch_delay_min": dur("toc", "ord"), "wait_min": dur("toc", "ia"),
                     "hospital_min": dur("ah", "mav")}
    negatives = []
    for measure, minutes in raw_durations.items():
        n_negative = int((minutes < 0).sum())
        negatives.append({"measure": measure, "defined": int((~np.isnan(minutes)).sum()),
                          "negative_set_to_missing": n_negative})
        df[measure] = np.where(minutes < 0, np.nan, minutes)
    save_table(pd.DataFrame(negatives), "dq_negative_durations.csv")
    for negative in negatives:
        log(f"{negative['measure']}: {negative['defined']} defined, "
            f"{negative['negative_set_to_missing']} negative set to missing")
    for measure in raw_durations:
        assert not (df[measure] < 0).any(), f"negative duration left in {measure}"
    check_passed("No negative duration is left")
    # rebuilt timestamps never precede the call unless flagged out of order
    precedes_call = (abs_secs[:, 1:] < abs_secs[:, [0]]) & ~out_of_order[:, 1:]
    assert not precedes_call.any(), "a stage precedes the call without being flagged"
    check_passed("No stage precedes the call without an out-of-order flag")

    # ---- local time -> UTC (for the weather join)
    section(8, "time zone and daylight saving")
    local_times = pd.DatetimeIndex(df.received_at)
    strict = local_times.tz_localize(config.LOCAL_TZ, ambiguous="NaT", nonexistent="NaT")
    ambiguous_as_summer = local_times.tz_localize(config.LOCAL_TZ, ambiguous=np.ones(len(local_times), bool),
                                                  nonexistent="shift_forward")
    is_nonexistent = local_times.tz_localize(config.LOCAL_TZ, ambiguous=np.ones(len(local_times), bool),
                                             nonexistent="NaT").isna()
    df["flag_dst_nonexistent"] = np.asarray(is_nonexistent).astype(int)
    df["flag_dst_ambiguous"] = (np.asarray(strict.isna()) & ~np.asarray(is_nonexistent)).astype(int)
    df["received_at_utc"] = ambiguous_as_summer.tz_convert("UTC").tz_localize(None)

    # ---- daylight-saving check: are the stamps Irish local time?
    ambulance_calls = df[df.service == "ambulance"]
    calls_at_1am = ambulance_calls[ambulance_calls.received_at.dt.hour == 1]
    sunday_calls = calls_at_1am[calls_at_1am.received_at.dt.day_of_week == 6]
    calls_per_sunday = sunday_calls.groupby(sunday_calls.received_at.dt.normalize()).size()
    all_sundays = pd.date_range(config.START_DATE, config.END_DATE, freq="W-SUN")
    calls_per_sunday = calls_per_sunday.reindex(all_sundays, fill_value=0)
    noon_offset = (pd.Series(all_sundays + pd.Timedelta(hours=12)).dt.tz_localize(config.LOCAL_TZ)
                   .dt.strftime("%z"))
    eve_offset = (pd.Series(all_sundays - pd.Timedelta(hours=12)).dt.tz_localize(config.LOCAL_TZ)
                  .dt.strftime("%z"))
    kind = np.where((eve_offset == "+0000") & (noon_offset == "+0100"),
                    "clocks go forward (01:00-01:59 does not exist)",
                    np.where((eve_offset == "+0100") & (noon_offset == "+0000"),
                             "clocks go back (01:00-01:59 happens twice)", "ordinary Sunday"))
    dst_check = pd.DataFrame({"kind": kind, "calls_01h": calls_per_sunday.to_numpy()}).groupby(
        "kind").calls_01h.agg(sundays="size", total_calls_received_01h="sum",
                              mean_calls_received_01h="mean", min_calls="min",
                              max_calls="max").reset_index()
    dst_check["mean_calls_received_01h"] = dst_check.mean_calls_received_01h.round(2)
    save_table(dst_check, "dq_dst_check.csv")
    for row in dst_check.itertuples():
        log(f"Mean calls received 01:00-01:59, {row.kind}: {row.mean_calls_received_01h}")
    log("Ambulance calls in the repeated hour when clocks go back (flagged): "
        f"{int(df.flag_dst_ambiguous[df.service == 'ambulance'].sum())}")

    # ---- arrival status and target usability
    section(9, "arrival status and other checks")
    has = lambda column: df[column].notna()
    status = np.select(
        [df.service == "fire", has("arrived_at"), has("left_scene_at") | has("at_hospital_at"),
         has("available_at"), has("closed_at")],
        ["fire", "arrival recorded", "no arrival time, but left scene or reached hospital",
         "no arrival time, crew later available", "no arrival time, only closed"],
        default="no arrival time, nothing after dispatch")
    df["arrival_status"] = status
    df["flag_wait_over_cap"] = (df.wait_min > config.WAIT_CAP_MIN).astype(int)
    df["wait_usable"] = ((df.service == "ambulance") & df.wait_min.notna()
                         & (df.wait_min <= config.WAIT_CAP_MIN)).astype(int)

    ambulance = df[df.service == "ambulance"]
    arrival_by_year = ambulance.groupby(["year", "arrival_status"]).size().unstack(fill_value=0)
    arrival_by_year["rows"] = arrival_by_year.sum(axis=1)
    save_table(arrival_by_year.reset_index(), "dq_arrival_status_by_year.csv")
    missing_by_priority = ambulance.assign(p=ambulance.priority.fillna("unknown")).groupby("p").agg(
        calls=("wait_min", "size"),
        no_arrival_time=("arrived_at", lambda arrivals: int(arrivals.isna().sum())),
        median_dispatch_delay_min=("dispatch_delay_min", "median")).reset_index()
    missing_by_priority["share_no_arrival_time"] = (missing_by_priority.no_arrival_time
                                                    / missing_by_priority.calls).round(4)
    save_table(missing_by_priority.rename(columns={"p": "priority"}), "dq_missing_arrival_by_priority.csv")
    missing_share_by_year = (ambulance.assign(p=ambulance.priority.fillna("unknown"),
                                              m=ambulance.arrived_at.isna())
                             .pivot_table(index="year", columns="p", values="m", aggfunc="mean").round(4))
    save_table(missing_share_by_year.reset_index(), "dq_missing_arrival_share_by_priority_year.csv")

    # ---- implausible durations per year
    rows = []
    for year, year_calls in ambulance.groupby("year"):
        summary = {"year": year, "calls": len(year_calls)}
        for column, label in (("dispatch_delay_min", "dispatch_delay"), ("wait_min", "wait"),
                              ("hospital_min", "hospital")):
            durations = year_calls[column].dropna()
            summary[f"{label}_defined"] = len(durations)
            for cut in (180, 360, 720):
                summary[f"{label}_over_{cut}"] = int((durations > cut).sum())
            summary[f"{label}_max"] = round(float(durations.max()), 1)
        rows.append(summary)
    save_table(pd.DataFrame(rows), "dq_long_durations_by_year.csv")

    # ---- fire files per year (2024 is not published)
    fire_per_year = df[df.service == "fire"].groupby("year").size().reindex(config.YEARS, fill_value=0)
    ambulance_per_year = ambulance.groupby("year").size().reindex(config.YEARS, fill_value=0)
    coverage = pd.DataFrame({"year": config.YEARS, "ambulance_rows": ambulance_per_year.to_numpy(),
                             "fire_rows": fire_per_year.to_numpy()})
    coverage["fire_file_published"] = (coverage.fire_rows > 0).astype(int)
    save_table(coverage, "dq_coverage_by_year.csv")
    log(f"Ambulance calls with no arrival time: {int(ambulance.arrived_at.isna().sum())}")
    log(f"Years with no fire file: {', '.join(str(year) for year in coverage.year[coverage.fire_rows == 0]) or 'none'}")

    # ---- row counts at each stage
    stage_counts = [
        (f"raw rows loaded, all files ({int(raw.year.min())}-{int(raw.year.max())})", len(raw)),
        ("raw ambulance rows, all files", int((raw.service == "ambulance").sum())),
        ("raw fire rows, all files", int((raw.service == "fire").sum())),
        (f"out of scope (before {config.YEARS[0]}), kept in raw tables only", int((~raw.in_scope).sum())),
        ("cleaned incidents 2016-2025 (table incidents)", len(df)),
        ("  of which ambulance calls", len(ambulance)),
        ("  of which fire incidents", int((df.service == "fire").sum())),
        ("ambulance: station not matched (kept, flagged)", int(ambulance.flag_station_unmatched.sum())),
        ("ambulance: priority unknown (kept, flagged)", int(ambulance.flag_priority_unknown.sum())),
        ("ambulance: exact duplicate of another row (kept, counted)", int(ambulance.dup.sum())),
        ("ambulance: no arrival time (excluded from the wait target)",
         int(ambulance.arrived_at.isna().sum())),
        ("ambulance: arrival before call after rebuild (excluded)",
         int((ambulance.arrived_at.notna() & ambulance.wait_min.isna()).sum())),
        (f"ambulance: wait over {config.WAIT_CAP_MIN} min (excluded as recording error)",
         int(ambulance.flag_wait_over_cap.sum())),
        ("ambulance calls usable for the wait target", int(ambulance.wait_usable.sum())),
    ]
    save_table(pd.DataFrame(stage_counts, columns=["stage", "rows"]), "row_counts_by_stage.csv")
    section(10, "rows by stage")
    for stage, rows_at_stage in stage_counts:
        log(f"{stage.strip()}: {rows_at_stage}")

    # ---- write the cleaned table
    section(11, "cleaned incidents table")
    out = df[["incident_id", "source_file", "row_number", "service", "date", "year", "station_id",
              "priority", "category"] + STAMP_COLS +
             ["received_at_utc", "dispatch_delay_min", "wait_min", "hospital_min", "arrival_status",
              "n_rollovers", "flag_multi_rollover", "flag_out_of_order", "flag_station_unmatched",
              "flag_priority_unknown", "flag_dst_ambiguous", "flag_dst_nonexistent",
              "flag_wait_over_cap", "wait_usable"]].rename(columns={"date": "incident_date"})
    out["incident_date"] = out.incident_date.dt.date
    write_table(engine, out, "incidents")
    finish("DATA CLEANING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
