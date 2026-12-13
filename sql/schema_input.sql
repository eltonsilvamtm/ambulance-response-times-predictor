-- Input tables. Student C does NOT create these: they are built by the
-- cleaning and feature steps (Student B) and arrive in
-- data/input/features_tables.sqlite. This file documents the layout that
-- 06_models_evaluation.py expects and is used by tools/refresh_input.py.
-- Local times are Irish wall-clock time; columns ending in _utc are UTC.

CREATE TABLE IF NOT EXISTS stations (
    station_id   INTEGER PRIMARY KEY,
    station_name TEXT NOT NULL,
    latitude     DOUBLE PRECISION,
    longitude    DOUBLE PRECISION,
    spellings    TEXT
);

CREATE TABLE IF NOT EXISTS incidents (
    incident_id     INTEGER PRIMARY KEY,
    source_file     TEXT NOT NULL,
    row_number      INTEGER NOT NULL,
    service         TEXT NOT NULL,          -- 'ambulance' or 'fire'
    incident_date   DATE NOT NULL,
    year            INTEGER NOT NULL,
    station_id      INTEGER,
    priority        TEXT,                   -- A B C D E O, NULL if unknown (ambulance only)
    category        TEXT,                   -- fire incident type as published (fire only)
    received_at     TIMESTAMP NOT NULL,     -- TOC
    dispatched_at   TIMESTAMP,              -- ORD
    mobile_at       TIMESTAMP,              -- MOB
    arrived_at      TIMESTAMP,              -- IA
    left_scene_at   TIMESTAMP,              -- LS
    at_hospital_at  TIMESTAMP,              -- AH
    available_at    TIMESTAMP,              -- MAV
    closed_at       TIMESTAMP,              -- CD
    received_at_utc TIMESTAMP,
    dispatch_delay_min DOUBLE PRECISION,    -- TOC -> ORD
    wait_min           DOUBLE PRECISION,    -- TOC -> IA
    hospital_min       DOUBLE PRECISION,    -- AH -> MAV
    arrival_status  TEXT,
    n_rollovers     INTEGER,
    flag_multi_rollover   INTEGER,
    flag_out_of_order     INTEGER,
    flag_station_unmatched INTEGER,
    flag_priority_unknown INTEGER,
    flag_dst_ambiguous    INTEGER,
    flag_dst_nonexistent  INTEGER,
    flag_wait_over_cap    INTEGER,
    wait_usable     INTEGER                 -- 1 if the call can be used for the wait target
);
CREATE INDEX IF NOT EXISTS ix_incidents_received ON incidents (received_at);
CREATE INDEX IF NOT EXISTS ix_incidents_dispatched ON incidents (dispatched_at);
CREATE INDEX IF NOT EXISTS ix_incidents_station_received ON incidents (station_id, received_at);
CREATE INDEX IF NOT EXISTS ix_incidents_service_received ON incidents (service, received_at);

CREATE TABLE IF NOT EXISTS incident_features (
    incident_id INTEGER PRIMARY KEY,
    -- time and calendar
    hour INTEGER, minute_of_day INTEGER, weekday INTEGER, is_weekend INTEGER,
    month INTEGER, day_of_year INTEGER, is_public_holiday INTEGER,
    -- live queue: only calls received earlier than this call
    q_waiting INTEGER,
    q_waiting_station INTEGER,
    q_waiting_same_or_higher INTEGER,
    q_waiting_long INTEGER,
    q_mean_age_min DOUBLE PRECISION,
    calls_last_hour INTEGER,
    calls_last_hour_station INTEGER,
    calls_last_3h INTEGER,
    q_in_progress INTEGER,
    recent_dispatch_n INTEGER,
    recent_dispatch_delay_mean DOUBLE PRECISION,
    recent_arrival_n INTEGER,
    recent_wait_mean DOUBLE PRECISION,
    -- fire and rescue load (NULL in 2024: no fire file published)
    fire_open INTEGER,
    fire_open_station INTEGER,
    fire_last_hour INTEGER,
    -- weather at the hour the call was received (UTC join)
    temperature_2m DOUBLE PRECISION,
    precipitation DOUBLE PRECISION,
    precipitation_3h DOUBLE PRECISION,
    snowfall DOUBLE PRECISION,
    wind_speed_10m DOUBLE PRECISION,
    wind_gusts_10m DOUBLE PRECISION,
    -- latest trolley count already published when the call was received
    trolleys_known DOUBLE PRECISION,
    trolleys_30d_avg_known DOUBLE PRECISION
);
