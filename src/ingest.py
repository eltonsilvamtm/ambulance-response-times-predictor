
"""
Student A - Raw Data Ingestion
Project: Ambulance Response Times in Dublin

Load the four original datasets into SQLite
using SQLAlchemy.
"""

import sys
import json
import hashlib
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text, event


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

import config


engine = create_engine(config.DB_URL)


if engine.dialect.name == "sqlite":

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, record):

        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


HEADER_MAP = {
    "id": "source_id",
    "date": "incident_date",
    "station name": "station_name",
    "station area": "station_name",
    "stat ids with stn name dub_station area": "station_name",
    "criticality": "criticality",
    "description": "description",
    "toc": "toc",
    "ord": "ord",
    "mob": "mob",
    "ia": "ia",
    "ls": "ls",
    "ah": "ah",
    "mav": "mav",
    "cd": "cd"
}


EXPECTED = {
    "raw_ambulance_incidents": 799993,
    "raw_fire_incidents": 109724,
    "raw_trolleys": 7306,
    "raw_weather": 87672,
    "source_manifest": 13
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def insert_manifest(connection, record):

    columns = [
        "source_file",
        "dataset_name",
        "resource_id",
        "source_url",
        "retrieved_at_utc",
        "source_last_modified",
        "licence",
        "sha256",
        "file_size_bytes",
        "record_count",
        "coverage_start",
        "coverage_end",
        "notes"
    ]

    values = {
        column: record.get(column)
        for column in columns
    }

    sql = (
        "INSERT INTO source_manifest ("
        + ", ".join(columns)
        + ") VALUES ("
        + ", ".join(":" + c for c in columns)
        + ")"
    )

    connection.execute(text(sql), values)


def load_incidents(connection):

    manifest = pd.read_csv(
        config.TAB_DIR / "source_manifest.csv",
        dtype=str,
        keep_default_na=False
    )

    if len(manifest) != 11:
        raise ValueError("Expected 11 DFB source files")

    for _, source in manifest.iterrows():

        service = source["service"]

        if service not in ["ambulance", "fire"]:
            raise ValueError("Unexpected service")

        path = Path(source["local_path"])

        if not path.is_absolute():
            path = ROOT / path

        if sha256(path) != source["sha256"]:
            raise ValueError(
                f"Checksum mismatch: {path.name}"
            )

        df = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig"
        )

        mapping = {}

        for column in df.columns:

            key = " ".join(
                column.strip().lower().split()
            )

            if key not in HEADER_MAP:
                raise ValueError(
                    f"Unknown header: {column}"
                )

            mapping[column] = HEADER_MAP[key]

        df = df.rename(columns=mapping)

        if df.columns.duplicated().any():
            raise ValueError("Duplicate mapped columns")

        category = (
            "criticality"
            if service == "ambulance"
            else "description"
        )

        required = [
            "source_id",
            "incident_date",
            "station_name",
            category,
            "toc", "ord", "mob", "ia",
            "ls", "ah", "mav", "cd"
        ]

        missing = set(required) - set(df.columns)

        if missing:

            if (
                missing == {"cd"}
                and service == "ambulance"
                and source["period"] == "2020-2022"
            ):

                df["cd"] = None

            else:

                raise ValueError(
                    f"Missing columns: {missing}"
                )

        df = df[required].copy()

        dates = pd.to_datetime(
            df["incident_date"],
            format="%d/%m/%Y",
            errors="raise"
        )

        df.insert(
            0, "source_file", path.name
        )

        df.insert(
            1, "row_number", range(1, len(df) + 1)
        )

        insert_manifest(connection, {
            "source_file": path.name,
            "dataset_name": service,
            "resource_id": source["resource_id"],
            "source_url": source["source_url"],
            "retrieved_at_utc":
                source["downloaded_at_utc"],
            "source_last_modified":
                source["source_last_modified"],
            "licence": source["licence"],
            "sha256": source["sha256"],
            "file_size_bytes": path.stat().st_size,
            "record_count": len(df),
            "coverage_start":
                dates.min().strftime("%Y-%m-%d"),
            "coverage_end":
                dates.max().strftime("%Y-%m-%d"),
            "notes": (
                "CD column absent in original file"
                if missing else None
            )
        })

        table = (
            "raw_ambulance_incidents"
            if service == "ambulance"
            else "raw_fire_incidents"
        )

        df.to_sql(
            table,
            connection,
            if_exists="append",
            index=False,
            chunksize=5000
        )

        print(
            f"Loaded {path.name}: "
            f"{len(df):,} rows",
            flush=True
        )


def category_codes(data, dimension_id):

    index = data["dimension"][
        dimension_id
    ]["category"]["index"]

    if isinstance(index, dict):
        return sorted(index, key=index.get)

    return list(index)


def load_trolleys(connection):

    path = (
        config.RAW_DIR / "trolleys"
        / "KTA02_original.json"
    )

    metadata = json.loads(
        (
            config.TAB_DIR
            / "trolley_source_inventory.json"
        ).read_text(encoding="utf-8")
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if data["id"] != [
        "STATISTIC",
        "TLIST(D1)",
        "C03789V04537"
    ]:
        raise ValueError("Unexpected CSO dimensions")

    statistics = category_codes(
        data, "STATISTIC"
    )

    days = category_codes(
        data, "TLIST(D1)"
    )

    regions = category_codes(
        data, "C03789V04537"
    )

    if regions != ["IE0"]:
        raise ValueError("Unexpected region")

    values = data["value"]

    records = []

    for s, statistic in enumerate(statistics):

        for d, day in enumerate(days):

            for r, region in enumerate(regions):

                position = (
                    (s * len(days) + d)
                    * len(regions) + r
                )

                if isinstance(values, dict):
                    value = values.get(str(position))
                else:
                    value = values[position]

                records.append({
                    "statistic": statistic,
                    "day_label": day,
                    "region_code": region,
                    "value": value,
                    "source_file": path.name
                })

    df = pd.DataFrame(records)

    if len(df) != 7306:
        raise ValueError("Unexpected trolley row count")

    if df["value"].isna().any():
        raise ValueError("Missing trolley values")

    insert_manifest(connection, {
        "source_file": path.name,
        "dataset_name": "hospital_trolleys",
        "resource_id": "KTA02",
        "source_url": metadata["source_url"],
        "retrieved_at_utc":
            metadata["retrieved_at_utc"],
        "source_last_modified":
            metadata.get("updated"),
        "sha256": sha256(path),
        "file_size_bytes": path.stat().st_size,
        "record_count": len(df),
        "coverage_start": config.START_DATE,
        "coverage_end": config.END_DATE,
        "notes": "National daily statistics at 08:00"
    })

    df.to_sql(
        "raw_trolleys",
        connection,
        if_exists="append",
        index=False,
        chunksize=5000
    )

    print(f"Loaded CSO trolleys: {len(df):,} rows")


def load_weather(connection):

    path = (
        config.RAW_DIR / "weather"
        / "dublin_weather_original.json"
    )

    metadata = json.loads(
        (
            config.TAB_DIR
            / "weather_source_inventory.json"
        ).read_text(encoding="utf-8")
    )

    if sha256(path) != metadata["sha256"]:
        raise ValueError("Weather checksum mismatch")

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    df = pd.DataFrame(data["hourly"])

    df = df.rename(
        columns={"time": "timestamp_utc"}
    )

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True,
        errors="raise"
    ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    df["source_file"] = path.name

    if len(df) != 87672:
        raise ValueError("Unexpected weather row count")

    if df["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate weather timestamps")

    insert_manifest(connection, {
        "source_file": path.name,
        "dataset_name": "historical_weather",
        "resource_id": "ERA5",
        "source_url": metadata["source_url"],
        "retrieved_at_utc":
            metadata["retrieved_at_utc"],
        "sha256": metadata["sha256"],
        "file_size_bytes": path.stat().st_size,
        "record_count": len(df),
        "coverage_start": config.START_DATE,
        "coverage_end": config.END_DATE,
        "notes": (
            "ERA5 grid: 53.25, -6.25; "
            "snow_depth entirely missing; UTC"
        )
    })

    df.to_sql(
        "raw_weather",
        connection,
        if_exists="append",
        index=False,
        chunksize=5000
    )

    print(f"Loaded ERA5 weather: {len(df):,} rows")


def main():

    print("=" * 60)
    print("STUDENT A - RAW DATA INGESTION")
    print("=" * 60)

    schema = (
        config.SQL_DIR / "schema.sql"
    ).read_text(encoding="utf-8")

    with engine.begin() as connection:

        for statement in schema.split(";"):

            if statement.strip():
                connection.execute(text(statement))

        # Safety check: do not overwrite existing data.

        for table in EXPECTED:

            count = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            ).scalar_one()

            if count != 0:
                raise RuntimeError(
                    f"{table} is not empty. "
                    "Ingestion stopped to protect data."
                )

        load_incidents(connection)
        load_trolleys(connection)
        load_weather(connection)

        print("\n" + "=" * 60)
        print("DATABASE ROW COUNTS")
        print("=" * 60)

        results = []

        for table, expected in EXPECTED.items():

            actual = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            ).scalar_one()

            print(
                f"{table}: {actual:,} "
                f"(expected {expected:,})"
            )

            if actual != expected:
                raise ValueError(
                    f"Row count mismatch: {table}"
                )

            results.append({
                "table": table,
                "expected_rows": expected,
                "actual_rows": actual,
                "status": "PASS"
            })

        if engine.dialect.name == "sqlite":

            violations = connection.execute(
                text("PRAGMA foreign_key_check")
            ).fetchall()

            if violations:
                raise ValueError(
                    "Foreign key violations detected"
                )

            print("\nForeign key check: PASS")

    pd.DataFrame(results).to_csv(
        config.TAB_DIR / "database_row_counts.csv",
        index=False
    )

    print("\nDatabase:", config.DB_PATH)

    if config.DB_PATH.exists():

        size = config.DB_PATH.stat().st_size

        print(
            f"Database size: "
            f"{size / 1024**2:.2f} MB"
        )

    print("\nDATA INGESTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
