"""Step 4. Build one feature row per ambulance call (table incident_features).

Leakage checks run every time:
  1. brute-force recount for a random sample of calls;
  2. "truncation" test: hide every event at or after a call's received time
     and recompute; the features must not change;
  3. an independent SQL query (sql/live_queue_check.sql) on the cleaned table.

Live-queue features are what the control room can see at the instant a call
arrives. Every count uses only calls received strictly earlier than the call
being scored; the call's own dispatch, arrival and later stamps are never
read. The counting functions take numpy arrays of seconds on one common
clock, where a stamp that has not happened (or is missing) is NaN.
"""
import numpy as np
import pandas as pd
from sqlalchemy import text

from common import (PRIORITY_RANK, STAMP_COLS, banner, check_passed, config, create_schema,
                    drop_tables, finish, get_engine, log, read_sql, require_tables, save_table,
                    section, write_table)

TIMESTAMP_COLS = STAMP_COLS + ["received_at_utc"]
EPOCH = pd.Timestamp("2016-01-01")
INF = np.inf
LIVE_FEATURES = ["q_waiting", "q_waiting_long", "q_waiting_station", "q_waiting_same_or_higher",
        "q_mean_age_min", "calls_last_hour", "calls_last_hour_station", "calls_last_3h",
        "q_in_progress", "recent_dispatch_n", "recent_dispatch_delay_mean", "recent_arrival_n",
        "recent_wait_mean"]
FIRE_FEATURES = ["fire_open", "fire_open_station", "fire_last_hour"]


def secs(timestamps: pd.Series) -> np.ndarray:
    """Convert timestamps to seconds since 1 January 2016.

    Args:
        timestamps: Series of local wall-clock timestamps.

    Returns:
        Array of seconds (float); NaN where the timestamp is missing.
    """
    seconds = (timestamps - EPOCH).dt.total_seconds().to_numpy(dtype=float)
    return seconds


def end_time(df: pd.DataFrame, order) -> np.ndarray:
    """First non-missing of several timestamp columns, as seconds.

    Used to decide when an incident stopped occupying a crew: the first column
    in the list that has a value is taken.

    Args:
        df: incidents DataFrame.
        order: column names, in order of preference.

    Returns:
        Array of seconds since 1 January 2016; NaN if every column is missing.
    """
    out = np.full(len(df), np.nan)
    for column in order:
        column_secs = secs(df[column])
        out = np.where(np.isnan(out), column_secs, out)
    return out


# ------------------------------------------------------- counting functions
def _count_le(sorted_vals, threshold):  # how many values <= threshold
    """Count how many values are less than or equal to threshold.

    Args:
        sorted_vals: array sorted in ascending order.
        threshold: one value or an array of values.

    Returns:
        The count(s), found by binary search.
    """
    return np.searchsorted(sorted_vals, threshold, side="right")


def _count_lt(sorted_vals, threshold):  # how many values < threshold
    """Count how many values are strictly less than threshold.

    Args:
        sorted_vals: array sorted in ascending order.
        threshold: one value or an array of values.

    Returns:
        The count(s), found by binary search.
    """
    return np.searchsorted(sorted_vals, threshold, side="left")


def _recent_count_and_mean(event_time, value, now, window):
    """Count events in the window before now and average a value over them.

    Used twice: for calls dispatched in the last hour (their dispatch delay)
    and for calls that reached the scene in the last hour (their wait).

    Args:
        event_time: time of each event in seconds; inf if it never happened.
        value: the quantity to average, in seconds, one per event.
        now: evaluation time(s), in seconds.
        window: length of the window before now, in seconds.

    Returns:
        (count, mean): events with now - window <= event_time < now, and the mean
        of value over them in minutes (NaN where the count is zero).
    """
    order = np.argsort(event_time, kind="stable")
    sorted_times = event_time[order]
    cumulative = np.concatenate([[0.0], np.cumsum(value[order])])
    n_before_now, n_before_start = _count_lt(sorted_times, now), _count_lt(sorted_times, now - window)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n_before_now > n_before_start,
                        (cumulative[n_before_now] - cumulative[n_before_start])
                        / (n_before_now - n_before_start) / 60.0, np.nan)
    return n_before_now - n_before_start, mean


def live_features(received, dispatched, arrived, occupied_until, station, rank):
    """Count what the control room can see when each call arrives.

    Every count uses only calls received strictly earlier than the call being
    scored. The idea: calls waiting at time t = calls received before t minus
    calls dispatched by t; both come from binary search on sorted arrays.

    Args:
        received: time each call was received, in seconds (never NaN).
        dispatched: time the first vehicle was ordered; NaN if missing.
        arrived: time of arrival at scene; NaN if missing.
        occupied_until: time the incident stopped occupying a crew; NaN if missing.
        station: station id per call (-1 if unknown).
        rank: priority rank 1 to 6 per call, 0 if unknown (6 = most urgent).

    Returns:
        dict of arrays, one value per call in the input order: q_waiting,
        q_waiting_long, q_waiting_station, calls_last_hour_station,
        q_waiting_same_or_higher, q_mean_age_min, calls_last_hour, calls_last_3h,
        q_in_progress, recent_dispatch_n, recent_dispatch_delay_mean,
        recent_arrival_n, recent_wait_mean.
    """
    n_calls = len(received)
    queue_window = config.QUEUE_WINDOW_MIN * 60.0
    long_queue_window = config.QUEUE_LONG_WINDOW_MIN * 60.0
    recent_window = config.RECENT_WINDOW_MIN * 60.0
    busy_cap = config.BUSY_CAP_MIN * 60.0
    wait_cap = config.WAIT_CAP_MIN * 60.0

    # A call dispatched in the same second it was received (or stamped out of
    # order) is treated as dispatched one second later, so that "dispatched by
    # time t" always implies "received before t".
    dispatch_time = np.where(np.isnan(dispatched), INF, np.maximum(dispatched, received + 1.0))
    wait_end = np.minimum(dispatch_time, received + queue_window)        # stops counting as waiting after 3 h
    wait_end_long = np.minimum(dispatch_time, received + long_queue_window)  # ... after 12 h for the long queue
    occupied_until_or_inf = np.where(np.isnan(occupied_until), INF, occupied_until)
    occupied_end = np.maximum(np.minimum(occupied_until_or_inf, dispatch_time + busy_cap), dispatch_time)
    delay = np.where(np.isfinite(dispatch_time), np.minimum(dispatch_time - received, wait_cap), 0.0)
    wait = arrived - received
    wait_ok = ~np.isnan(wait) & (wait >= 0) & (wait <= wait_cap)
    arrival_time = np.where(wait_ok, arrived, INF)

    now = received
    out = {}

    def waiting(mask_src, mask_eval, dispatch_times=wait_end):
        """Calls received before now and not yet dispatched at now.

        Args:
            mask_src: which calls may be counted as waiting.
            mask_eval: which calls the count is evaluated for.
            dispatch_times: dispatch times to use (capped at 3 hours by default).

        Returns:
            Array of counts, one per call selected by mask_eval.
        """
        src_received = np.sort(received[mask_src])
        src_dispatch = np.sort(dispatch_times[mask_src])
        return _count_lt(src_received, now[mask_eval]) - _count_le(src_dispatch, now[mask_eval])

    all_calls = np.ones(n_calls, bool)
    out["q_waiting"] = waiting(all_calls, all_calls)
    out["q_waiting_long"] = waiting(all_calls, all_calls, wait_end_long) - out["q_waiting"]

    # same station area
    waiting_station = np.zeros(n_calls, dtype=np.int64)
    recent_station = np.zeros(n_calls, dtype=np.int64)
    for station_id in np.unique(station):
        in_station = station == station_id
        waiting_station[in_station] = waiting(in_station, in_station)
        station_received = np.sort(received[in_station])
        recent_station[in_station] = (_count_lt(station_received, now[in_station])
                                      - _count_lt(station_received, now[in_station] - recent_window))
    out["q_waiting_station"] = waiting_station
    out["calls_last_hour_station"] = recent_station

    # waiting calls of the same or a more urgent priority
    waiting_higher = np.zeros(n_calls, dtype=np.int64)
    for priority_rank in np.unique(rank):
        at_rank = rank == priority_rank
        waiting_higher[at_rank] = waiting(rank >= priority_rank, at_rank)
    out["q_waiting_same_or_higher"] = waiting_higher

    # mean time the waiting calls have waited so far (minutes)
    sorted_received = np.sort(received)
    cum_received = np.concatenate([[0.0], np.cumsum(sorted_received - sorted_received[0])])
    dispatch_order = np.argsort(wait_end, kind="stable")
    sorted_dispatch = wait_end[dispatch_order]
    cum_received_by_dispatch = np.concatenate([[0.0],
                                               np.cumsum(received[dispatch_order] - sorted_received[0])])
    n_received, n_dispatched = _count_lt(sorted_received, now), _count_le(sorted_dispatch, now)
    n_waiting = n_received - n_dispatched
    sum_received_waiting = cum_received[n_received] - cum_received_by_dispatch[n_dispatched]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["q_mean_age_min"] = np.where(
            n_waiting > 0,
            ((now - sorted_received[0]) * n_waiting - sum_received_waiting) / n_waiting / 60.0, 0.0)

    out["calls_last_hour"] = n_received - _count_lt(sorted_received, now - recent_window)
    out["calls_last_3h"] = n_received - _count_lt(sorted_received, now - queue_window)

    # incidents dispatched and still occupying a crew
    out["q_in_progress"] = _count_le(np.sort(dispatch_time), now) - _count_le(np.sort(occupied_end), now)

    # calls dispatched in the last hour: how long had they waited for dispatch?
    out["recent_dispatch_n"], out["recent_dispatch_delay_mean"] = _recent_count_and_mean(
        dispatch_time, delay, now, recent_window)
    # calls that reached the scene in the last hour: how long had they waited?
    out["recent_arrival_n"], out["recent_wait_mean"] = _recent_count_and_mean(
        arrival_time, np.where(wait_ok, wait, 0.0), now, recent_window)
    return out


def fire_features(now, station, fire_received, fire_end, fire_station):
    """Count fire and rescue incidents open when each ambulance call arrives.

    A fire incident counts as open for at most config.FIRE_OPEN_CAP_MIN minutes
    and for at least one second.

    Args:
        now: time each ambulance call was received, in seconds.
        station: station id per ambulance call.
        fire_received: time each fire incident was received.
        fire_end: time each fire incident ended; NaN if missing.
        fire_station: station id per fire incident.

    Returns:
        dict of arrays, one value per ambulance call: fire_open, fire_last_hour,
        fire_open_station.
    """
    open_cap = config.FIRE_OPEN_CAP_MIN * 60.0
    recent_window = config.RECENT_WINDOW_MIN * 60.0
    fire_end = np.where(np.isnan(fire_end), INF, fire_end)
    fire_end = np.maximum(np.minimum(fire_end, fire_received + open_cap), fire_received + 1.0)
    sorted_received, sorted_end = np.sort(fire_received), np.sort(fire_end)
    out = {"fire_open": _count_lt(sorted_received, now) - _count_le(sorted_end, now),
           "fire_last_hour": (_count_lt(sorted_received, now)
                              - _count_lt(sorted_received, now - recent_window))}
    open_by_station = np.zeros(len(now), dtype=np.int64)
    for station_id in np.unique(station):
        in_station, fire_in_station = station == station_id, fire_station == station_id
        open_by_station[in_station] = (_count_lt(np.sort(fire_received[fire_in_station]), now[in_station])
                                       - _count_le(np.sort(fire_end[fire_in_station]), now[in_station]))
    out["fire_open_station"] = open_by_station
    return out


# --------------------------------------------------------------- the step
def main():
    """Build the feature table and test it for leakage.

    Creates one row per ambulance call with calendar, live-queue, fire-load,
    weather and trolley features, each using only information that existed when
    the call was received. Then runs the leakage checks: a brute-force recount,
    a truncation test, an independent SQL query and a check that no outcome
    column is present.

    Args:
        None. Settings come from config.

    Returns:
        None. Raises AssertionError if any leakage check finds a mismatch or a
        call has no matching weather hour; nothing is written to the database
        in that case.

    Writes:
        Table incident_features; outputs/tables/leakage_checks.csv and
        feature_coverage.csv.
    """
    banner("STUDENT B - FEATURES AND LEAKAGE CHECKS")
    engine = get_engine()
    section(1, "cleaned incidents")
    require_tables(engine, ["incidents", "calendar", "weather_hourly"],
                   "These tables are built by the cleaning step. Run python src/03_clean.py "
                   "(or python run.py --student-b) first.")
    drop_tables(engine, ["incident_features"])
    create_schema(engine)
    select_columns = "incident_id, service, year, station_id, priority, " + ", ".join(TIMESTAMP_COLS)
    incidents = read_sql(f"SELECT {select_columns} FROM incidents", engine, parse_dates=TIMESTAMP_COLS)
    ambulance = (incidents[incidents.service == "ambulance"].sort_values(["received_at", "incident_id"])
                 .reset_index(drop=True))
    fire = (incidents[incidents.service == "fire"].sort_values(["received_at", "incident_id"])
            .reset_index(drop=True))
    log(f"Ambulance calls: {len(ambulance)}")
    log(f"Fire incidents: {len(fire)}")

    received, dispatched, arrived = (secs(ambulance.received_at), secs(ambulance.dispatched_at),
                                     secs(ambulance.arrived_at))
    # a crew is taken to be occupied until MAV; if that is missing, until CD;
    # if both are missing, until the last stamp that was recorded
    occupied_until = end_time(ambulance, ["available_at", "closed_at", "at_hospital_at", "left_scene_at",
                                          "arrived_at", "mobile_at", "dispatched_at"])
    station = ambulance.station_id.fillna(-1).to_numpy(dtype=int)
    rank = ambulance.priority.map(PRIORITY_RANK).fillna(0).to_numpy(dtype=int)
    section(2, "features")
    live = live_features(received, dispatched, arrived, occupied_until, station, rank)

    fire_received = secs(fire.received_at)
    fire_end = end_time(fire, ["closed_at", "available_at", "arrived_at", "mobile_at", "dispatched_at"])
    fire_station = fire.station_id.fillna(-1).to_numpy(dtype=int)
    fire_load = fire_features(received, station, fire_received, fire_end, fire_station)
    fire_years = set(fire.year.unique())
    no_fire = ~ambulance.year.isin(fire_years).to_numpy()

    features = pd.DataFrame({"incident_id": ambulance.incident_id})
    received_at = ambulance.received_at
    features["hour"] = received_at.dt.hour
    features["minute_of_day"] = received_at.dt.hour * 60 + received_at.dt.minute
    features["weekday"] = received_at.dt.day_of_week
    features["is_weekend"] = (features.weekday >= 5).astype(int)
    features["month"] = received_at.dt.month
    features["day_of_year"] = received_at.dt.day_of_year
    calendar = read_sql("SELECT date, is_public_holiday, trolleys_8am, trolleys_30d_avg FROM calendar",
                        engine, parse_dates=["date"]).set_index("date")
    day = received_at.dt.normalize()
    features["is_public_holiday"] = day.map(calendar.is_public_holiday).to_numpy()
    for column in LIVE_FEATURES:
        features[column] = live[column]
    for column in FIRE_FEATURES:
        features[column] = np.where(no_fire, np.nan, fire_load[column].astype(float))

    # weather: the hour (UTC) in which the call was received. Open-Meteo's
    # hourly precipitation is the total for the hour ending at the timestamp,
    # so the value for the floor of the call time is already complete.
    weather = read_sql("SELECT * FROM weather_hourly", engine, parse_dates=["hour_utc"]).set_index("hour_utc")
    hour_utc = ambulance.received_at_utc.dt.floor("h")
    for column in ["temperature_2m", "precipitation", "precipitation_3h", "snowfall", "wind_speed_10m",
                   "wind_gusts_10m"]:
        features[column] = hour_utc.map(weather[column]).to_numpy()
    n_no_weather = int(features.temperature_2m.isna().sum())

    # trolleys: latest count that had been published when the call came in
    known_day = day.where(received_at.dt.hour >= config.TROLLEY_KNOWN_FROM_HOUR, day - pd.Timedelta(days=1))
    features["trolleys_known"] = known_day.map(calendar.trolleys_8am).to_numpy()
    features["trolleys_30d_avg_known"] = known_day.map(calendar.trolleys_30d_avg).to_numpy()
    log(f"Live-queue features: {len(LIVE_FEATURES)}")
    log(f"Fire-load features: {len(FIRE_FEATURES)}")
    log(f"Feature columns built here: {features.shape[1] - 1} (priority and station are read from incidents)")

    # ------------------------------------------------------- leakage checks
    section(3, "leakage checks")
    random_generator = np.random.default_rng(config.SEED)
    sample = random_generator.choice(len(ambulance), 300, replace=False)
    checks = []

    # 1. brute force, written independently of the vectorised code
    queue_window, recent_window = config.QUEUE_WINDOW_MIN * 60, config.RECENT_WINDOW_MIN * 60
    mismatches = 0
    for call in sample:
        now = received[call]
        earlier = received < now
        n_waiting = int((earlier & (received > now - queue_window) & ~(dispatched <= now)).sum())
        n_waiting_station = int((earlier & (received > now - queue_window) & ~(dispatched <= now)
                                 & (station == station[call])).sum())
        n_waiting_higher = int((earlier & (received > now - queue_window) & ~(dispatched <= now)
                                & (rank >= rank[call])).sum())
        n_last_hour = int((earlier & (received >= now - recent_window)).sum())
        dispatch_time = np.maximum(dispatched, received + 1)
        occupied_end = np.maximum(np.minimum(occupied_until, dispatch_time + config.BUSY_CAP_MIN * 60),
                                  dispatch_time)
        n_in_progress = int(((dispatch_time <= now) & (occupied_end > now)).sum())
        recent_dispatch = (dispatch_time < now) & (dispatch_time >= now - recent_window)
        mean_delay = (np.minimum(dispatch_time[recent_dispatch] - received[recent_dispatch],
                                 config.WAIT_CAP_MIN * 60).mean() / 60 if recent_dispatch.any() else np.nan)
        actual = (live["q_waiting"][call], live["q_waiting_station"][call],
                  live["q_waiting_same_or_higher"][call], live["calls_last_hour"][call],
                  live["q_in_progress"][call])
        matches = actual == (n_waiting, n_waiting_station, n_waiting_higher, n_last_hour, n_in_progress) and (
            (np.isnan(mean_delay) and np.isnan(live["recent_dispatch_delay_mean"][call]))
            or abs(mean_delay - live["recent_dispatch_delay_mean"][call]) < 1e-6)
        mismatches += not matches
    checks.append({"check": "brute-force recount of live-queue features", "calls_tested": len(sample),
                   "mismatches": mismatches})
    assert mismatches == 0, "live-queue features disagree with the brute-force recount"
    check_passed(f"Brute-force recount of live-queue features: {len(sample)} calls, 0 mismatches")

    # 2. truncation: nothing at or after the call's received time may matter
    mismatches = 0
    fire_mismatches = 0
    for call in sample[:100]:
        now = received[call]
        in_window = (received <= now) & (received >= now - 86400)
        hide = lambda times: np.where(times >= now, np.nan, times)      # "has not happened yet"
        truncated = live_features(received[in_window], hide(dispatched[in_window]), hide(arrived[in_window]),
                                  hide(occupied_until[in_window]), station[in_window], rank[in_window])
        truncated_index = int(np.searchsorted(np.flatnonzero(in_window), call))
        for column in LIVE_FEATURES:
            truncated_value, full_value = truncated[column][truncated_index], live[column][call]
            if not ((np.isnan(truncated_value) and np.isnan(full_value))
                    or abs(truncated_value - full_value) < 1e-6):
                mismatches += 1
        fire_in_window = (fire_received < now) & (fire_received >= now - 86400)
        truncated_fire = fire_features(received[[call]], station[[call]], fire_received[fire_in_window],
                                       hide(fire_end[fire_in_window]), fire_station[fire_in_window])
        for column in FIRE_FEATURES:
            fire_mismatches += int(truncated_fire[column][0] != fire_load[column][call])
    checks.append({"check": "truncation test: hide all events at or after the call, recompute (ambulance queue)",
                   "calls_tested": 100, "mismatches": mismatches})
    checks.append({"check": "truncation test (fire-load features)", "calls_tested": 100,
                   "mismatches": fire_mismatches})
    assert mismatches == 0 and fire_mismatches == 0, "a feature changed when future events were hidden"
    check_passed("Truncation test, ambulance queue: 100 calls, 0 mismatches")
    check_passed("Truncation test, fire load: 100 calls, 0 mismatches")

    # 3. independent SQL query on the cleaned table
    sql = text("\n".join(line for line in (config.SQL_DIR / "live_queue_check.sql").read_text().splitlines()
                         if not line.strip().startswith("--")))
    mismatches = 0
    with engine.connect() as con:
        for call in sample[:150]:
            now = ambulance.received_at.iloc[call]
            fmt = lambda stamp: stamp.strftime("%Y-%m-%d %H:%M:%S.%f")
            row = con.execute(sql, {"t": fmt(now),
                                    "t_minus_3h": fmt(now - pd.Timedelta(minutes=config.QUEUE_WINDOW_MIN)),
                                    "t_minus_1h": fmt(now - pd.Timedelta(minutes=config.RECENT_WINDOW_MIN)),
                                    "t_minus_12h": fmt(now - pd.Timedelta(minutes=config.FIRE_OPEN_CAP_MIN)),
                                    "station_id": int(station[call])}).one()
            expected = [live["q_waiting"][call], live["q_waiting_station"][call],
                        live["calls_last_hour"][call]]
            actual = [row.q_waiting, row.q_waiting_station, row.calls_last_hour]
            if not no_fire[call]:
                expected.append(fire_load["fire_open"][call]); actual.append(row.fire_open)
            if station[call] == -1:
                expected.pop(1); actual.pop(1)
            mismatches += int(expected != actual)
    checks.append({"check": "independent SQL query (sql/live_queue_check.sql)", "calls_tested": 150,
                   "mismatches": mismatches})
    assert mismatches == 0, "SQL cross-check disagrees with the Python features"
    check_passed("Independent SQL query (sql/live_queue_check.sql): 150 calls, 0 mismatches")

    # 4. feature columns contain nothing derived from the call's own outcome
    outcome_columns = {"dispatch_delay_min", "wait_min", "hospital_min", "dispatched_at", "arrived_at"}
    assert not outcome_columns & set(features.columns)
    check_passed("No feature column is taken from the call's own dispatch or arrival")
    checks.append({"check": "feature table has no column taken from the call's own dispatch/arrival",
                   "calls_tested": len(features), "mismatches": 0})
    save_table(pd.DataFrame(checks), "leakage_checks.csv")

    coverage = pd.DataFrame([
        {"item": "ambulance calls with features", "value": len(features)},
        {"item": "calls with no weather match", "value": n_no_weather},
        {"item": "calls with no trolley count (first day of the series)",
         "value": int(features.trolleys_known.isna().sum())},
        {"item": "calls with no fire-load features (2024, no fire file)", "value": int(no_fire.sum())},
        {"item": "calls received in the repeated hour when clocks go back", "value":
            int(read_sql("SELECT SUM(flag_dst_ambiguous) AS n FROM incidents WHERE service='ambulance'", engine).n[0])},
        {"item": "mean calls waiting (all years)", "value": round(float(features.q_waiting.mean()), 2)},
        {"item": "share of calls whose crew end time is not MAV (fallback used)", "value":
            round(float(ambulance.available_at.isna().mean()), 4)},
    ])
    save_table(coverage, "feature_coverage.csv")
    assert n_no_weather == 0, "some calls did not match a weather hour"
    section(4, "feature coverage")
    check_passed("Every call matched a weather hour")
    for item, value in zip(coverage["item"], coverage["value"]):
        log(f"{item[0].upper() + item[1:]}: {int(value) if float(value).is_integer() else value}")

    features = features.drop(columns=["q_waiting_long"]).assign(q_waiting_long=live["q_waiting_long"])
    section(5, "feature table")
    write_table(engine, features, "incident_features")
    finish("FEATURES COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
