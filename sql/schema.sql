
-- =====================================================
-- PROJECT: Ambulance Response Times in Dublin
-- STUDENT A: Raw Data Database Schema
-- STUDY PERIOD: 2016-2025
-- =====================================================


-- 1. Data provenance and source metadata

CREATE TABLE IF NOT EXISTS source_manifest (

    source_file TEXT PRIMARY KEY,

    dataset_name TEXT NOT NULL,

    resource_id TEXT,

    source_url TEXT NOT NULL,

    retrieved_at_utc TEXT,

    source_last_modified TEXT,

    licence TEXT,

    sha256 TEXT NOT NULL,

    file_size_bytes BIGINT,

    record_count INTEGER,

    coverage_start TEXT,

    coverage_end TEXT,

    notes TEXT
);


-- 2. Raw ambulance incident data

CREATE TABLE IF NOT EXISTS raw_ambulance_incidents (

    source_file TEXT NOT NULL,

    row_number INTEGER NOT NULL,

    source_id TEXT,

    incident_date TEXT,

    station_name TEXT,

    criticality TEXT,

    toc TEXT,

    ord TEXT,

    mob TEXT,

    ia TEXT,

    ls TEXT,

    ah TEXT,

    mav TEXT,

    cd TEXT,

    PRIMARY KEY (source_file, row_number),

    FOREIGN KEY (source_file)
        REFERENCES source_manifest(source_file)
);


-- 3. Raw fire incident data

CREATE TABLE IF NOT EXISTS raw_fire_incidents (

    source_file TEXT NOT NULL,

    row_number INTEGER NOT NULL,

    source_id TEXT,

    incident_date TEXT,

    station_name TEXT,

    description TEXT,

    toc TEXT,

    ord TEXT,

    mob TEXT,

    ia TEXT,

    ls TEXT,

    ah TEXT,

    mav TEXT,

    cd TEXT,

    PRIMARY KEY (source_file, row_number),

    FOREIGN KEY (source_file)
        REFERENCES source_manifest(source_file)
);


-- 4. Raw hospital trolley statistics

CREATE TABLE IF NOT EXISTS raw_trolleys (

    statistic TEXT NOT NULL,

    day_label TEXT NOT NULL,

    region_code TEXT NOT NULL,

    value DOUBLE PRECISION,

    source_file TEXT NOT NULL,

    PRIMARY KEY (
        statistic,
        day_label,
        region_code
    ),

    FOREIGN KEY (source_file)
        REFERENCES source_manifest(source_file)
);


-- 5. Raw historical weather data

CREATE TABLE IF NOT EXISTS raw_weather (

    timestamp_utc TEXT PRIMARY KEY,

    temperature_2m DOUBLE PRECISION,

    apparent_temperature DOUBLE PRECISION,

    relative_humidity_2m DOUBLE PRECISION,

    precipitation DOUBLE PRECISION,

    rain DOUBLE PRECISION,

    snowfall DOUBLE PRECISION,

    snow_depth DOUBLE PRECISION,

    weather_code INTEGER,

    surface_pressure DOUBLE PRECISION,

    wind_speed_10m DOUBLE PRECISION,

    wind_gusts_10m DOUBLE PRECISION,

    source_file TEXT NOT NULL,

    FOREIGN KEY (source_file)
        REFERENCES source_manifest(source_file)
);


-- 6. Database indexes

CREATE INDEX IF NOT EXISTS
    ix_raw_ambulance_date
ON raw_ambulance_incidents (incident_date);


CREATE INDEX IF NOT EXISTS
    ix_raw_ambulance_station
ON raw_ambulance_incidents (station_name);


CREATE INDEX IF NOT EXISTS
    ix_raw_fire_date
ON raw_fire_incidents (incident_date);


CREATE INDEX IF NOT EXISTS
    ix_raw_fire_station
ON raw_fire_incidents (station_name);


CREATE INDEX IF NOT EXISTS
    ix_raw_trolleys_day
ON raw_trolleys (day_label);
