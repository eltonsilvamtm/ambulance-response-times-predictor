
"""
Student A - Independent Database Validation

Project: Ambulance Response Times in Dublin

Validate database integrity, provenance,
temporal coverage and known data limitations.
"""

import sys
import hashlib
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


engine = create_engine(config.DB_URL)

EXPECTED = {
    "raw_ambulance_incidents": 799993,
    "raw_fire_incidents": 109724,
    "raw_trolleys": 7306,
    "raw_weather": 87672,
    "source_manifest": 13
}

results = []


def check(name, actual, expected):

    passed = actual == expected

    results.append({
        "check": name,
        "actual": actual,
        "expected": expected,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name}: {actual}"
    )


def query(connection, sql):

    return connection.execute(
        text(sql)
    ).scalar_one()


def main():

    print("=" * 65)
    print("STUDENT A - DATABASE VALIDATION")
    print("=" * 65)

    if not config.DB_PATH.exists():
        raise FileNotFoundError(config.DB_PATH)

    with engine.connect() as connection:

        # 1. Database integrity

        print("\n1. DATABASE INTEGRITY")

        if engine.dialect.name == "sqlite":

            integrity = query(
                connection,
                "PRAGMA integrity_check"
            )

            check(
                "SQLite integrity",
                integrity,
                "ok"
            )

            violations = connection.execute(
                text("PRAGMA foreign_key_check")
            ).fetchall()

            check(
                "Foreign key violations",
                len(violations),
                0
            )

        # 2. Row counts

        print("\n2. ROW COUNTS")

        for table, expected in EXPECTED.items():

            actual = query(
                connection,
                f"SELECT COUNT(*) FROM {table}"
            )

            check(table, actual, expected)

        # 3. Source provenance

        print("\n3. SOURCE PROVENANCE")

        manifest = pd.read_sql(
            text("SELECT * FROM source_manifest"),
            connection
        )

        source_results = []

        table_map = {
            "ambulance": "raw_ambulance_incidents",
            "fire": "raw_fire_incidents",
            "hospital_trolleys": "raw_trolleys",
            "historical_weather": "raw_weather"
        }

        for _, source in manifest.iterrows():

            filename = source["source_file"]

            matches = list(
                config.RAW_DIR.rglob(filename)
            )

            if len(matches) != 1:

                check(
                    f"Unique source file: {filename}",
                    len(matches),
                    1
                )

                continue

            path = matches[0]

            checksum = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            check(
                f"SHA-256: {filename}",
                checksum == source["sha256"],
                True
            )

            check(
                f"File size: {filename}",
                path.stat().st_size,
                int(source["file_size_bytes"])
            )

            table = table_map[source["dataset_name"]]

            actual = connection.execute(
                text(
                    f"SELECT COUNT(*) FROM {table} "
                    "WHERE source_file = :filename"
                ),
                {"filename": filename}
            ).scalar_one()

            expected = int(source["record_count"])

            check(
                f"Source rows: {filename}",
                actual,
                expected
            )

            source_results.append({
                "source_file": filename,
                "table": table,
                "expected_rows": expected,
                "actual_rows": actual,
                "checksum_verified":
                    checksum == source["sha256"]
            })

        pd.DataFrame(source_results).to_csv(
            config.TAB_DIR
            / "database_source_validation.csv",
            index=False
        )

        # 4. Annual incident coverage

        print("\n4. ANNUAL INCIDENT COVERAGE")

        annual_frames = []

        for service in ["ambulance", "fire"]:

            table = f"raw_{service}_incidents"

            annual = pd.read_sql(
                text(f"""
                    SELECT
                        SUBSTR(incident_date, 7, 4)
                            AS year,
                        COUNT(*) AS records
                    FROM {table}
                    GROUP BY
                        SUBSTR(incident_date, 7, 4)
                    ORDER BY year
                """),
                connection
            )

            annual["service"] = service
            annual_frames.append(annual)

        annual = pd.concat(
            annual_frames,
            ignore_index=True
        )

        coverage = annual.pivot(
            index="year",
            columns="service",
            values="records"
        ).reindex(
            [str(y) for y in range(2016, 2026)]
        ).astype("Int64")

        print(coverage.to_string())

        coverage.to_csv(
            config.TAB_DIR
            / "database_annual_coverage.csv"
        )

        check(
            "Ambulance years",
            int(coverage["ambulance"].notna().sum()),
            10
        )

        check(
            "Fire years",
            int(coverage["fire"].notna().sum()),
            9
        )

        check(
            "Fire 2024 unavailable",
            bool(pd.isna(coverage.loc["2024", "fire"])),
            True
        )

        # 5. Known missing columns

        print("\n5. KNOWN DATA LIMITATIONS")

        missing_cd = query(
            connection,
            """
            SELECT COUNT(*)
            FROM raw_ambulance_incidents
            WHERE source_file =
                'da-opendata-2020-to-2022-with-stn-area.csv'
            AND cd IS NULL
            """
        )

        check(
            "Missing CD in 2020-2022 source",
            missing_cd,
            236564
        )

        missing_snow = query(
            connection,
            """
            SELECT COUNT(*)
            FROM raw_weather
            WHERE snow_depth IS NULL
            """
        )

        check(
            "Missing snow depth",
            missing_snow,
            87672
        )

        # 6. Trolley coverage

        print("\n6. HOSPITAL TROLLEY COVERAGE")

        trolley = pd.read_sql(
            text("""
                SELECT statistic, day_label,
                       region_code, value
                FROM raw_trolleys
            """),
            connection
        )

        expected_days = pd.date_range(
            config.START_DATE,
            config.END_DATE,
            freq="D"
        )

        check(
            "Trolley statistics",
            sorted(trolley["statistic"].unique()),
            ["KTA02C01", "KTA02C02"]
        )

        check(
            "Trolley regions",
            sorted(trolley["region_code"].unique()),
            ["IE0"]
        )

        for statistic, group in trolley.groupby(
            "statistic"
        ):

            dates = pd.DatetimeIndex(
                pd.to_datetime(
                    group["day_label"],
                    format="%YM%mD%d",
                    errors="raise"
                )
            )

            check(
                f"{statistic} missing dates",
                len(expected_days.difference(dates)),
                0
            )

            check(
                f"{statistic} extra dates",
                len(dates.difference(expected_days)),
                0
            )

            check(
                f"{statistic} duplicate dates",
                int(dates.duplicated().sum()),
                0
            )

        check(
            "Missing trolley values",
            int(trolley["value"].isna().sum()),
            0
        )

        # 7. Weather coverage

        print("\n7. WEATHER COVERAGE")

        weather = pd.read_sql(
            text("SELECT * FROM raw_weather"),
            connection
        )

        timestamps = pd.DatetimeIndex(
            pd.to_datetime(
                weather["timestamp_utc"],
                utc=True,
                errors="raise"
            )
        )

        expected_hours = pd.date_range(
            "2016-01-01 00:00",
            "2025-12-31 23:00",
            freq="h",
            tz="UTC"
        )

        check(
            "Missing weather hours",
            len(expected_hours.difference(timestamps)),
            0
        )

        check(
            "Extra weather hours",
            len(timestamps.difference(expected_hours)),
            0
        )

        check(
            "Duplicate weather timestamps",
            int(timestamps.duplicated().sum()),
            0
        )

        weather_columns = [
            c for c in weather.columns
            if c not in [
                "timestamp_utc",
                "source_file",
                "snow_depth"
            ]
        ]

        for column in weather_columns:

            check(
                f"Missing weather: {column}",
                int(weather[column].isna().sum()),
                0
            )

        # 8. Missing incident values

        print("\n8. INCIDENT MISSINGNESS PROFILE")

        missing_results = []

        for service in ["ambulance", "fire"]:

            table = f"raw_{service}_incidents"

            category = (
                "criticality"
                if service == "ambulance"
                else "description"
            )

            columns = [
                "source_id",
                "incident_date",
                "station_name",
                category,
                "toc", "ord", "mob", "ia",
                "ls", "ah", "mav", "cd"
            ]

            total = query(
                connection,
                f"SELECT COUNT(*) FROM {table}"
            )

            for column in columns:

                missing = query(
                    connection,
                    f"""
                    SELECT COUNT(*)
                    FROM {table}
                    WHERE {column} IS NULL
                       OR TRIM({column}) = ''
                       OR LOWER(TRIM({column})) = 'null'
                    """
                )

                percentage = round(
                    missing / total * 100,
                    4
                )

                missing_results.append({
                    "service": service,
                    "column": column,
                    "total_rows": total,
                    "missing_values": missing,
                    "missing_percentage": percentage
                })

                print(
                    f"{service:10} {column:15} "
                    f"{missing:>8,} "
                    f"({percentage:.2f}%)"
                )

        pd.DataFrame(missing_results).to_csv(
            config.TAB_DIR
            / "database_missingness.csv",
            index=False
        )

    # 9. Final validation report

    report = pd.DataFrame(results)

    report.to_csv(
        config.TAB_DIR
        / "database_validation_report.csv",
        index=False
    )

    passed = int(
        (report["status"] == "PASS").sum()
    )

    failed = int(
        (report["status"] == "FAIL").sum()
    )

    print("\n" + "=" * 65)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 65)

    print("Total checks:", len(report))
    print("Passed:", passed)
    print("Failed:", failed)

    print(
        "Database size:",
        round(config.DB_PATH.stat().st_size / 1024**2, 2),
        "MiB"
    )

    print(
        "Reports saved to:",
        config.TAB_DIR
    )

    if failed:
        raise SystemExit(
            "DATABASE VALIDATION FAILED"
        )

    print(
        "\nDATABASE VALIDATION COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
