"""
Student A - Database Validation and Statistical Analysis
Project: Ambulance Response Times in Dublin
Study period: 2016-2025

Reads the raw tables in the project database. The steps run in this order:

1. Database validation: integrity, provenance, temporal coverage and known
   data limitations.
2. Database ER diagram: drawn from the actual database schema.
3. Exploratory trends: annual, monthly, hourly and weekday demand, missing
   arrival timestamps, national hospital congestion.
4. Statistical missingness analysis: missing arrival timestamps against
   year, station and priority.
5. Hospital congestion analysis: national trolley counts against Dublin
   response times (exploratory, not causal).
6. Adjusted regression and sensitivity analysis: OLS with HAC (Newey-West)
   standard errors and sensitivity checks.

Each step starts from matplotlib's default settings.

Usage:
    python src/05_data_analysis.py
"""

import hashlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.patches import FancyBboxPatch
from scipy.stats import chi2_contingency, pearsonr, spearmanr
from sqlalchemy import create_engine, inspect, text

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

import config  # noqa: E402

# ============================================================================
# Database validation
# Student A - Independent Database Validation
# Project: Ambulance Response Times in Dublin
# Validate database integrity, provenance,
# temporal coverage and known data limitations.
# ============================================================================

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

def validate_database():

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


# ============================================================================
# Database ER diagram
# Student A - Entity Relationship Diagram
# Automatically generate an ER diagram
# from the actual SQLite database schema.
# ============================================================================

TABLES = [
    "source_manifest",
    "raw_ambulance_incidents",
    "raw_fire_incidents",
    "raw_trolleys",
    "raw_weather"
]

POSITIONS = {
    "source_manifest": (5.5, 11),
    "raw_ambulance_incidents": (0.5, 5.5),
    "raw_fire_incidents": (5.5, 5.5),
    "raw_trolleys": (10.5, 5.5),
    "raw_weather": (15.5, 5.5)
}

WIDTH = 4.5

def generate_erd():

    inspector = inspect(engine)

    fig, ax = plt.subplots(
        figsize=(22, 17)
    )

    fig.patch.set_facecolor("white")

    ax.set_xlim(0, 21)
    ax.set_ylim(0, 17)
    ax.axis("off")

    boxes = {}

    with engine.connect() as connection:

        for table in TABLES:

            columns = inspector.get_columns(table)

            primary_keys = inspector.get_pk_constraint(
                table
            )["constrained_columns"]

            foreign_keys = {
                column
                for fk in inspector.get_foreign_keys(table)
                for column in fk["constrained_columns"]
            }

            row_count = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            ).scalar_one()

            x, y = POSITIONS[table]

            height = 0.95 + len(columns) * 0.27

            color = (
                "#176B58"
                if table == "source_manifest"
                else "#245B88"
            )

            box = FancyBboxPatch(
                (x, y - height),
                WIDTH,
                height,
                boxstyle="round,pad=0.03",
                facecolor="#F7FAFC",
                edgecolor=color,
                linewidth=1.5
            )

            ax.add_patch(box)

            header = FancyBboxPatch(
                (x, y - 0.45),
                WIDTH,
                0.45,
                boxstyle="round,pad=0.02",
                facecolor=color,
                edgecolor=color
            )

            ax.add_patch(header)

            ax.text(
                x + WIDTH / 2,
                y - 0.22,
                table,
                ha="center",
                va="center",
                fontsize=11,
                color="white",
                fontweight="bold"
            )

            for i, column in enumerate(columns):

                name = column["name"]

                markers = []

                if name in primary_keys:
                    markers.append("PK")

                if name in foreign_keys:
                    markers.append("FK")

                prefix = (
                    "/".join(markers)
                    if markers else ""
                )

                ax.text(
                    x + 0.12,
                    y - 0.72 - i * 0.27,
                    prefix,
                    fontsize=8,
                    color=color,
                    fontweight="bold"
                )

                ax.text(
                    x + 0.8,
                    y - 0.72 - i * 0.27,
                    name,
                    fontsize=9,
                    color="#172B3A"
                )

                ax.text(
                    x + WIDTH - 0.12,
                    y - 0.72 - i * 0.27,
                    str(column["type"]),
                    fontsize=7,
                    ha="right",
                    color="#536575"
                )

            ax.text(
                x + WIDTH / 2,
                y - height + 0.13,
                f"{row_count:,} records",
                fontsize=9,
                ha="center",
                color=color,
                fontweight="bold"
            )

            boxes[table] = {
                "x": x,
                "y": y,
                "height": height
            }

    parent = boxes["source_manifest"]

    parent_x = parent["x"] + WIDTH / 2
    parent_y = parent["y"] - parent["height"]

    for table in TABLES:

        if table == "source_manifest":
            continue

        child = boxes[table]

        child_x = child["x"] + WIDTH / 2
        child_y = child["y"]

        middle_y = (parent_y + child_y) / 2

        ax.plot(
            [parent_x, parent_x, child_x, child_x],
            [parent_y, middle_y, middle_y, child_y],
            color="#657786",
            linewidth=1.3
        )

        ax.text(
            child_x + 0.1,
            child_y + 0.1,
            "N",
            fontsize=10,
            fontweight="bold"
        )

    ax.text(
        parent_x + 0.1,
        parent_y - 0.2,
        "1",
        fontsize=10,
        fontweight="bold"
    )

    ax.text(
        10.5,
        14.7,
        "Ambulance Response Times in Dublin",
        fontsize=23,
        ha="center",
        fontweight="bold",
        color="#172B3A"
    )

    ax.text(
        10.5,
        14.1,
        "Raw Data Layer - Entity Relationship Diagram",
        fontsize=16,
        ha="center",
        color="#536575"
    )

    ax.text(
        10.5,
        13.6,
        "2016-2025 | SQLite | SQLAlchemy | Student A",
        fontsize=12,
        ha="center",
        color="#536575"
    )

    ax.text(
        10.5,
        0.25,
        "PK = Primary Key | FK = Foreign Key | "
        "1:N = One-to-Many Relationship",
        fontsize=11,
        ha="center"
    )

    config.FIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for extension in ["png", "pdf", "svg"]:

        output = (
            config.FIG_DIR
            / f"raw_database_erd.{extension}"
        )

        fig.savefig(
            output,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Saved:", output)

    plt.close(fig)

    print("\nER DIAGRAM GENERATED SUCCESSFULLY")


# ============================================================================
# Exploratory trends
# Student A - Exploratory Data Analysis
# Project: Ambulance Response Times in Dublin
# Period: 2016-2025
# Analysis:
# 1. Annual incident trends
# 2. Monthly seasonality
# 3. Hourly demand
# 4. Weekday demand
# 5. Missing arrival timestamps
# 6. National hospital congestion trends
# ============================================================================

def save_table(df, name):

    path = config.TAB_DIR / f"{name}.csv"

    df.to_csv(path, index=False)

    print("Saved table:", path.name)

def trends_save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        path = (
            config.FIG_DIR
            / f"{name}.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

    print("Saved figure:", name)

def trends_load_data():

    with engine.connect() as connection:

        ambulance = pd.read_sql(
            text("""
                SELECT incident_date,
                       station_name,
                       criticality,
                       toc,
                       ia
                FROM raw_ambulance_incidents
            """),
            connection
        )

        fire = pd.read_sql(
            text("""
                SELECT incident_date
                FROM raw_fire_incidents
            """),
            connection
        )

        trolleys = pd.read_sql(
            text("""
                SELECT day_label, value
                FROM raw_trolleys
                WHERE statistic = 'KTA02C01'
                  AND region_code = 'IE0'
            """),
            connection
        )

    for df in [ambulance, fire]:

        df["date"] = pd.to_datetime(
            df["incident_date"],
            format="%d/%m/%Y",
            errors="raise"
        )

        df["year"] = df["date"].dt.year

    ambulance["month"] = (
        ambulance["date"].dt.month
    )

    ambulance["weekday"] = (
        ambulance["date"].dt.day_of_week
    )

    call_time = pd.to_datetime(
        ambulance["toc"].str.strip(),
        format="%H:%M:%S",
        errors="coerce"
    )

    ambulance["hour"] = call_time.dt.hour

    arrival = (
        ambulance["ia"]
        .fillna("")
        .str.strip()
        .str.lower()
    )

    ambulance["missing_arrival"] = (
        arrival.isin(["", "null"])
    )

    trolleys["date"] = pd.to_datetime(
        trolleys["day_label"],
        format="%YM%mD%d",
        errors="raise"
    )

    trolleys["year"] = (
        trolleys["date"].dt.year
    )

    print("Ambulance rows:", len(ambulance))
    print("Fire rows:", len(fire))
    print("Trolley days:", len(trolleys))

    print(
        "Unparsed call times:",
        int(call_time.isna().sum())
    )

    return ambulance, fire, trolleys

def annual_trends(ambulance, fire):

    print("\n1. ANNUAL INCIDENT TRENDS")

    annual = pd.DataFrame({
        "ambulance_calls":
            ambulance.groupby("year").size(),
        "fire_calls":
            fire.groupby("year").size()
    })

    annual = annual.reindex(
        range(2016, 2026)
    )

    annual.index.name = "year"

    annual["ambulance_yoy_pct"] = (
        annual["ambulance_calls"]
        .pct_change(fill_method=None) * 100
    )

    annual["fire_yoy_pct"] = (
        annual["fire_calls"]
        .pct_change(fill_method=None) * 100
    )

    print(annual.round(2).to_string())

    save_table(
        annual.reset_index(),
        "raw_trend_annual"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        annual.index,
        annual["ambulance_calls"],
        marker="o",
        label="Ambulance"
    )

    ax.plot(
        annual.index,
        annual["fire_calls"],
        marker="s",
        label="Fire"
    )

    ax.set_title(
        "Annual Emergency Incident Volume"
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Recorded incidents")
    ax.set_xticks(annual.index)
    ax.legend()

    ax.annotate(
        "2024 fire data unavailable",
        xy=(2024, 13000),
        xytext=(2020.5, 28000),
        arrowprops={"arrowstyle": "->"}
    )

    trends_save_figure(fig, "raw_trend_annual")

def monthly_trends(ambulance):

    print("\n2. MONTHLY SEASONALITY")

    calendar = pd.DataFrame({
        "date": pd.date_range(
            config.START_DATE,
            config.END_DATE,
            freq="D"
        )
    })

    calendar["month"] = (
        calendar["date"].dt.month
    )

    daily = (
        ambulance.groupby("date")
        .size()
        .rename("calls")
    )

    calendar = calendar.merge(
        daily,
        left_on="date",
        right_index=True,
        how="left"
    )

    print(
        "Days without incident records:",
        int(calendar["calls"].isna().sum())
    )

    monthly = (
        calendar.groupby("month")["calls"]
        .agg(["sum", "mean", "count"])
        .reset_index()
        .rename(columns={
            "sum": "total_calls",
            "mean": "mean_daily_calls",
            "count": "observed_days"
        })
    )

    print(monthly.round(2).to_string(index=False))

    save_table(monthly, "raw_trend_monthly")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        monthly["month"],
        monthly["mean_daily_calls"]
    )

    ax.set_xticks(
        range(1, 13),
        ["Jan", "Feb", "Mar", "Apr",
         "May", "Jun", "Jul", "Aug",
         "Sep", "Oct", "Nov", "Dec"]
    )

    ax.set_title("Monthly Ambulance Demand")
    ax.set_ylabel("Mean calls per observed day")

    trends_save_figure(fig, "raw_trend_monthly")

def hourly_trends(ambulance):

    print("\n3. HOURLY DEMAND")

    hourly = (
        ambulance.groupby("hour")
        .size()
        .reindex(range(24), fill_value=0)
        .rename("calls")
        .reset_index()
    )

    hourly["percentage"] = (
        hourly["calls"]
        / hourly["calls"].sum() * 100
    )

    print(hourly.round(2).to_string(index=False))

    save_table(hourly, "raw_trend_hourly")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        hourly["hour"],
        hourly["calls"],
        marker="o"
    )

    ax.set_title("Ambulance Demand by Hour")
    ax.set_xlabel("Recorded hour of call")
    ax.set_ylabel("Total calls, 2016-2025")
    ax.set_xticks(range(24))

    trends_save_figure(fig, "raw_trend_hourly")

def weekday_trends(ambulance):

    print("\n4. WEEKDAY DEMAND")

    calendar = pd.DataFrame({
        "date": pd.date_range(
            config.START_DATE,
            config.END_DATE,
            freq="D"
        )
    })

    daily = (
        ambulance.groupby("date")
        .size()
        .rename("calls")
    )

    calendar = calendar.merge(
        daily,
        left_on="date",
        right_index=True,
        how="left"
    )

    calendar["weekday"] = (
        calendar["date"].dt.day_of_week
    )

    weekday = (
        calendar.groupby("weekday")["calls"]
        .agg(["sum", "mean", "count"])
        .reset_index()
        .rename(columns={
            "sum": "total_calls",
            "mean": "mean_daily_calls",
            "count": "observed_days"
        })
    )

    weekday["day"] = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday",
        "Sunday"
    ]

    print(weekday.round(2).to_string(index=False))

    save_table(weekday, "raw_trend_weekday")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        weekday["day"],
        weekday["mean_daily_calls"]
    )

    ax.set_title("Ambulance Demand by Weekday")
    ax.set_ylabel("Mean calls per observed day")

    plt.xticks(rotation=25)

    trends_save_figure(fig, "raw_trend_weekday")

def missingness_analysis(ambulance):

    print("\n5. MISSING ARRIVAL TIMESTAMPS")

    for group in [
        "year",
        "station_name",
        "criticality"
    ]:

        profile = (
            ambulance.groupby(
                group,
                dropna=False
            )["missing_arrival"]
            .agg(["size", "sum", "mean"])
            .reset_index()
            .rename(columns={
                "size": "total_records",
                "sum": "missing_arrival",
                "mean": "missing_rate"
            })
        )

        profile["missing_pct"] = (
            profile["missing_rate"] * 100
        )

        save_table(
            profile,
            f"raw_missing_arrival_by_{group}"
        )

        if group == "year":

            print(
                profile.round(4)
                .to_string(index=False)
            )

            fig, ax = plt.subplots(
                figsize=(10, 5)
            )

            ax.bar(
                profile["year"],
                profile["missing_pct"]
            )

            ax.set_title(
                "Missing Arrival Timestamps by Year"
            )

            ax.set_ylabel("Missing arrival (%)")
            ax.set_xlabel("Year")
            ax.set_xticks(range(2016, 2026))
            ax.set_ylim(0, 100)

            trends_save_figure(
                fig,
                "raw_missing_arrival_by_year"
            )

def trolley_trends(trolleys):

    print("\n6. NATIONAL HOSPITAL CONGESTION")

    annual = (
        trolleys.groupby("year")["value"]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )

    print(annual.round(2).to_string(index=False))

    save_table(
        annual,
        "raw_trolley_annual"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        annual["year"],
        annual["mean"],
        marker="o"
    )

    ax.set_title(
        "National Hospital Trolley Counts"
    )

    ax.set_ylabel("Mean daily patients on trolleys")
    ax.set_xlabel("Year")
    ax.set_xticks(range(2016, 2026))

    trends_save_figure(fig, "raw_trolley_annual")

def raw_trends():
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.2
    })


    print("=" * 65)
    print("STUDENT A - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    ambulance, fire, trolleys = trends_load_data()

    annual_trends(ambulance, fire)
    monthly_trends(ambulance)
    hourly_trends(ambulance)
    weekday_trends(ambulance)
    missingness_analysis(ambulance)
    trolley_trends(trolleys)

    print("\n" + "=" * 65)
    print("EXPLORATORY ANALYSIS COMPLETED")
    print("=" * 65)


# ============================================================================
# Statistical missingness analysis
# Student A - Statistical Missingness Analysis
# Investigate associations between missing arrival
# timestamps and observed incident characteristics.
# ============================================================================

def missingness_load_data():

    with engine.connect() as connection:

        df = pd.read_sql(
            text("""
                SELECT incident_date,
                       station_name,
                       criticality,
                       ia
                FROM raw_ambulance_incidents
            """),
            connection
        )

    df["year"] = pd.to_datetime(
        df["incident_date"],
        format="%d/%m/%Y",
        errors="raise"
    ).dt.year

    df["missing_arrival"] = (
        df["ia"]
        .fillna("")
        .str.strip()
        .str.lower()
        .isin(["", "null"])
    )

    for column in ["station_name", "criticality"]:

        df[column] = (
            df[column]
            .fillna("")
            .str.strip()
            .str.upper()
            .replace("", "UNKNOWN")
        )

    return df

def analyse_group(df, variable):

    print("\n" + "=" * 60)
    print("VARIABLE:", variable)
    print("=" * 60)

    contingency = pd.crosstab(
        df[variable],
        df["missing_arrival"]
    )

    chi2, p_value, dof, expected = (
        chi2_contingency(
            contingency,
            correction=False
        )
    )

    n = contingency.to_numpy().sum()

    rows, columns = contingency.shape

    cramers_v = np.sqrt(
        chi2 / (
            n * min(rows - 1, columns - 1)
        )
    )

    profile = (
        df.groupby(variable)["missing_arrival"]
        .agg(["size", "sum", "mean"])
        .reset_index()
        .rename(columns={
            "size": "total_records",
            "sum": "missing_records",
            "mean": "missing_rate"
        })
    )

    profile["missing_pct"] = (
        profile["missing_rate"] * 100
    )

    profile = profile.sort_values(
        "missing_pct",
        ascending=False
    )

    profile.to_csv(
        config.TAB_DIR
        / f"statistical_missingness_{variable}.csv",
        index=False
    )

    print("Chi-square:", round(chi2, 4))
    print("Degrees of freedom:", dof)
    print("P-value:", f"{p_value:.6e}")
    print("Cramer's V:", round(cramers_v, 6))
    print("Minimum expected count:", expected.min())

    print("\nMissingness profile:")

    print(
        profile.head(30)
        .round(4)
        .to_string(index=False)
    )

    # Show categories with at least 100 records.
    # This threshold affects visualisation only.

    plot_data = profile[
        profile["total_records"] >= 100
    ].sort_values("missing_pct")

    fig, ax = plt.subplots(
        figsize=(
            10,
            max(5, len(plot_data) * 0.35)
        )
    )

    ax.barh(
        plot_data[variable].astype(str),
        plot_data["missing_pct"]
    )

    overall_rate = (
        df["missing_arrival"].mean() * 100
    )

    ax.axvline(
        overall_rate,
        linestyle="--",
        label=f"Overall: {overall_rate:.2f}%"
    )

    ax.set_xlabel(
        "Missing arrival timestamps (%)"
    )

    ax.set_title(
        f"Arrival Missingness by {variable}"
    )

    ax.legend()

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            config.FIG_DIR
            / (
                f"statistical_missingness_"
                f"{variable}.{extension}"
            ),
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

    return {
        "variable": variable,
        "sample_size": int(n),
        "chi_square": chi2,
        "degrees_of_freedom": dof,
        "p_value": p_value,
        "cramers_v": cramers_v,
        "minimum_expected_count":
            float(expected.min()),
        "expected_cells_below_5":
            int((expected < 5).sum()),
        "total_cells": int(expected.size),
        "significant_at_0_05":
            bool(p_value < 0.05),
        "significant_bonferroni":
            bool(p_value < 0.05 / 3)
    }

def analyse_missingness():

    print("=" * 60)
    print("STATISTICAL MISSINGNESS ANALYSIS")
    print("=" * 60)

    df = missingness_load_data()

    print("Total records:", len(df))

    print(
        "Missing arrival timestamps:",
        int(df["missing_arrival"].sum())
    )

    print(
        "Overall missingness:",
        round(
            df["missing_arrival"].mean() * 100,
            4
        ),
        "%"
    )

    results = []

    for variable in [
        "year",
        "station_name",
        "criticality"
    ]:

        results.append(
            analyse_group(df, variable)
        )

    report = pd.DataFrame(results)

    report.to_csv(
        config.TAB_DIR
        / "missingness_statistical_tests.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("STATISTICAL TEST SUMMARY")
    print("=" * 60)

    print(report.to_string(index=False))

    print(
        "\nSTATISTICAL ANALYSIS COMPLETED"
    )


# ============================================================================
# Hospital congestion analysis
# Student A - Preliminary Hospital Congestion Analysis
# Investigate associations between national hospital
# trolley counts and Dublin ambulance response times.
# This is exploratory analysis, not causal inference.
# ============================================================================

# Preliminary quality threshold.
MAX_RESPONSE_MINUTES = 1440

def hospital_load_data():

    with engine.connect() as connection:

        ambulance = pd.read_sql(
            text("""
                SELECT incident_date, toc, ia
                FROM raw_ambulance_incidents
            """),
            connection
        )

        trolleys = pd.read_sql(
            text("""
                SELECT day_label, value
                FROM raw_trolleys
                WHERE statistic = 'KTA02C01'
                  AND region_code = 'IE0'
            """),
            connection
        )

    ambulance["date"] = pd.to_datetime(
        ambulance["incident_date"],
        format="%d/%m/%Y",
        errors="raise"
    )

    trolleys["date"] = pd.to_datetime(
        trolleys["day_label"],
        format="%YM%mD%d",
        errors="raise"
    )

    trolleys = (
        trolleys[["date", "value"]]
        .rename(columns={"value": "trolley_count"})
        .sort_values("date")
    )

    trolleys["trolley_previous_day"] = (
        trolleys["trolley_count"].shift(1)
    )

    return ambulance, trolleys

def calculate_response_times(df):

    print("\n1. RESPONSE TIME CALCULATION")

    toc = pd.to_timedelta(
        df["toc"].str.strip(),
        errors="coerce"
    )

    ia = pd.to_timedelta(
        df["ia"].str.strip(),
        errors="coerce"
    )

    valid_clock = (
        toc.ge(pd.Timedelta(0))
        & toc.lt(pd.Timedelta(days=1))
        & ia.ge(pd.Timedelta(0))
        & ia.lt(pd.Timedelta(days=1))
    )

    minutes = (
        ia - toc
    ).dt.total_seconds() / 60

    minutes = minutes.where(valid_clock)

    midnight = minutes.lt(0)

    print("Total incidents:", len(df))
    print("Unparsed or invalid clocks:",
          int(minutes.isna().sum()))
    print("Possible midnight crossings:",
          int(midnight.sum()))

    # Provisional assumption:
    # negative differences cross midnight.
    minutes = minutes.where(
        ~midnight,
        minutes + 1440
    )

    df["response_minutes"] = minutes

    valid = (
        df["response_minutes"].ge(0)
        & df["response_minutes"].le(
            MAX_RESPONSE_MINUTES
        )
    )

    df["valid_response"] = valid

    df["long_wait"] = (
        df["response_minutes"].gt(60)
        .where(valid)
    )

    print("Valid responses:", int(valid.sum()))
    print("Excluded responses:", int((~valid).sum()))

    clean = df.loc[valid].copy()

    print("\nRESPONSE TIME STATISTICS:")

    print(
        clean["response_minutes"]
        .describe(
            percentiles=[
                0.25, 0.5, 0.75,
                0.90, 0.95, 0.99
            ]
        )
    )

    print(
        "Long waits (>60 minutes):",
        int(clean["long_wait"].sum())
    )

    print(
        "Long wait percentage:",
        round(clean["long_wait"].mean() * 100, 4)
    )

    return df

def daily_summary(df, trolleys):

    print("\n2. DAILY SUMMARY")

    total = (
        df.groupby("date")
        .size()
        .rename("total_calls")
    )

    valid = df[df["valid_response"]]

    daily = valid.groupby("date").agg(
        valid_calls=("response_minutes", "size"),
        mean_response=("response_minutes", "mean"),
        median_response=("response_minutes", "median"),
        p90_response=(
            "response_minutes",
            lambda x: x.quantile(0.90)
        ),
        long_wait_rate=("long_wait", "mean")
    )

    daily = total.to_frame().join(daily)

    daily["long_wait_pct"] = (
        daily["long_wait_rate"] * 100
    )

    daily["valid_response_pct"] = (
        daily["valid_calls"]
        / daily["total_calls"] * 100
    )

    daily = (
        daily.reset_index()
        .merge(
            trolleys,
            on="date",
            how="left",
            validate="one_to_one"
        )
    )

    daily.to_csv(
        config.TAB_DIR
        / "preliminary_hospital_daily.csv",
        index=False
    )

    print("Daily records:", len(daily))
    print(
        "Missing trolley values:",
        daily["trolley_count"].isna().sum()
    )

    return daily

def correlation_analysis(daily):

    print("\n3. CORRELATION ANALYSIS")

    results = []

    for exposure in [
        "trolley_count",
        "trolley_previous_day"
    ]:

        for outcome in [
            "total_calls",
            "mean_response",
            "median_response",
            "p90_response",
            "long_wait_pct",
            "valid_response_pct"
        ]:

            pair = daily[
                [exposure, outcome]
            ].dropna()

            x = pd.to_numeric(
                pair[exposure], errors="raise"
            ).to_numpy(dtype=np.float64)

            y = pd.to_numeric(
                pair[outcome], errors="raise"
            ).to_numpy(dtype=np.float64)

            pearson = pearsonr(x, y)

            spearman = spearmanr(x, y)

            results.append({
                "exposure": exposure,
                "outcome": outcome,
                "days": len(pair),
                "pearson_r": pearson.statistic,
                "pearson_p": pearson.pvalue,
                "spearman_rho": spearman.statistic,
                "spearman_p": spearman.pvalue
            })

    report = pd.DataFrame(results)

    report.to_csv(
        config.TAB_DIR
        / "preliminary_hospital_correlations.csv",
        index=False
    )

    print(report.to_string(index=False))

def annual_response_analysis(daily):

    print("\n4. ANNUAL RESPONSE TRENDS")

    daily = daily.copy()

    daily["year"] = daily["date"].dt.year

    daily["weighted_response"] = (
        daily["mean_response"]
        * daily["valid_calls"]
    )

    daily["long_wait_calls"] = (
        daily["long_wait_rate"]
        * daily["valid_calls"]
    )

    annual = daily.groupby("year").agg(
        total_calls=("total_calls", "sum"),
        valid_calls=("valid_calls", "sum"),
        weighted_response=("weighted_response", "sum"),
        long_wait_calls=("long_wait_calls", "sum"),
        mean_trolleys=("trolley_count", "mean")
    )

    annual["mean_response_minutes"] = (
        annual["weighted_response"]
        / annual["valid_calls"]
    )

    annual["long_wait_pct"] = (
        annual["long_wait_calls"]
        / annual["valid_calls"] * 100
    )

    annual = annual.reset_index()

    annual.to_csv(
        config.TAB_DIR
        / "preliminary_annual_response.csv",
        index=False
    )

    print(annual.round(4).to_string(index=False))

    return annual

def hospital_save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            config.FIG_DIR
            / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

def create_figures(daily, annual):

    print("\n5. GENERATING FIGURES")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        daily["trolley_count"],
        daily["mean_response"],
        alpha=0.20,
        s=12
    )

    ax.set_title(
        "National Hospital Congestion and "
        "Dublin Ambulance Response Time"
    )

    ax.set_xlabel("Daily national trolley count")
    ax.set_ylabel("Mean response time (minutes)")

    hospital_save_figure(
        fig,
        "preliminary_trolleys_response"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        daily["trolley_count"],
        daily["long_wait_pct"],
        alpha=0.20,
        s=12
    )

    ax.set_title(
        "Hospital Congestion and Long Ambulance Waits"
    )

    ax.set_xlabel("Daily national trolley count")
    ax.set_ylabel("Responses exceeding 60 minutes (%)")

    hospital_save_figure(
        fig,
        "preliminary_trolleys_long_wait"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        annual["year"],
        annual["mean_response_minutes"],
        marker="o"
    )

    ax.set_title("Annual Mean Ambulance Response Time")
    ax.set_xlabel("Year")
    ax.set_ylabel("Response time (minutes)")
    ax.set_xticks(range(2016, 2026))

    hospital_save_figure(
        fig,
        "preliminary_annual_response"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        annual["year"],
        annual["long_wait_pct"],
        marker="o"
    )

    ax.set_title("Annual Percentage of Long Ambulance Waits")
    ax.set_xlabel("Year")
    ax.set_ylabel("Responses exceeding 60 minutes (%)")
    ax.set_xticks(range(2016, 2026))

    hospital_save_figure(
        fig,
        "preliminary_annual_long_wait"
    )

def hospital_analysis():

    print("=" * 65)
    print("STUDENT A - HOSPITAL CONGESTION ANALYSIS")
    print("=" * 65)

    ambulance, trolleys = hospital_load_data()

    ambulance = calculate_response_times(
        ambulance
    )

    daily = daily_summary(
        ambulance,
        trolleys
    )

    correlation_analysis(daily)

    annual = annual_response_analysis(daily)

    create_figures(daily, annual)

    print("\n" + "=" * 65)
    print("HOSPITAL ANALYSIS COMPLETED")
    print("=" * 65)


# ============================================================================
# Adjusted regression and sensitivity
# Student A - Adjusted Regression and Sensitivity Analysis
# Project: Ambulance Response Times in Dublin
# Study period: 2016-2025
# Methods:
# - Ordinary Least Squares regression
# - HAC (Newey-West) standard errors
# - Temporal adjustment
# - Missingness sensitivity analysis
# - Response-time threshold sensitivity analysis
# All results are exploratory and non-causal.
# ============================================================================

HAC_LAGS = 7

def load_daily_data():

    path = (
        config.TAB_DIR
        / "preliminary_hospital_daily.csv"
    )

    df = pd.read_csv(
        path,
        parse_dates=["date"]
    )

    df = df.sort_values("date").reset_index(
        drop=True
    )

    df["year"] = df["date"].dt.year

    df["month"] = df["date"].dt.month

    df["weekday"] = df["date"].dt.day_of_week

    df["trolleys_100"] = (
        df["trolley_count"] / 100
    )

    df["previous_trolleys_100"] = (
        df["trolley_previous_day"] / 100
    )

    print("Daily observations:", len(df))

    return df

def fit_model(
    df,
    outcome,
    exposure,
    controls,
    model_name,
    lags=HAC_LAGS
):

    formula = f"{outcome} ~ {exposure}"

    if controls:
        formula += " + " + controls

    model = smf.ols(
        formula,
        data=df,
        missing="drop"
    ).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": lags}
    )

    ci = model.conf_int().loc[exposure]

    result = {
        "model": model_name,
        "outcome": outcome,
        "exposure": exposure,
        "observations": int(model.nobs),
        "coefficient": float(
            model.params[exposure]
        ),
        "standard_error": float(
            model.bse[exposure]
        ),
        "ci_lower": float(ci.iloc[0]),
        "ci_upper": float(ci.iloc[1]),
        "p_value": float(
            model.pvalues[exposure]
        ),
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(
            model.rsquared_adj
        ),
        "hac_lags": lags,
        "formula": formula
    }

    print("\nMODEL:", model_name)
    print("Outcome:", outcome)
    print("Exposure:", exposure)
    print("Observations:", int(model.nobs))
    print("Coefficient:", round(
        result["coefficient"], 4
    ))
    print("95% CI:", round(
        result["ci_lower"], 4
    ), "to", round(
        result["ci_upper"], 4
    ))
    print("P-value:", f"{result['p_value']:.6e}")
    print("R-squared:", round(model.rsquared, 4))

    return result

def adjusted_regression(df):

    print("\n1. ADJUSTED REGRESSION")

    results = []

    temporal_controls = (
        "C(year) + C(month) + C(weekday)"
    )

    operational_controls = (
        temporal_controls + " + total_calls"
    )

    completeness_controls = (
        operational_controls
        + " + valid_response_pct"
    )

    specifications = [
        ("M1_Unadjusted", ""),
        ("M2_Temporal", temporal_controls),
        ("M3_Operational", operational_controls),
        ("M4_Completeness", completeness_controls)
    ]

    for outcome in [
        "mean_response",
        "long_wait_pct"
    ]:

        for exposure in [
            "trolleys_100",
            "previous_trolleys_100"
        ]:

            sample = df.dropna(
                subset=[
                    outcome,
                    exposure,
                    "total_calls",
                    "valid_response_pct"
                ]
            ).copy()

            for name, controls in specifications:

                results.append(
                    fit_model(
                        sample,
                        outcome,
                        exposure,
                        controls,
                        name
                    )
                )

    report = pd.DataFrame(results)

    report.to_csv(
        config.TAB_DIR
        / "adjusted_regression_results.csv",
        index=False
    )

    return report

def hac_sensitivity(df):

    print("\n2. HAC LAG SENSITIVITY")

    results = []

    controls = (
        "C(year) + C(month) + C(weekday)"
        " + total_calls"
    )

    for outcome in [
        "mean_response",
        "long_wait_pct"
    ]:

        for lags in [7, 14, 30]:

            results.append(
                fit_model(
                    df,
                    outcome,
                    "previous_trolleys_100",
                    controls,
                    "HAC_Sensitivity",
                    lags=lags
                )
            )

    report = pd.DataFrame(results)

    report.to_csv(
        config.TAB_DIR
        / "hac_sensitivity_results.csv",
        index=False
    )

    return report

def response_threshold_sensitivity():

    print("\n3. RESPONSE TIME SENSITIVITY")

    with engine.connect() as connection:

        df = pd.read_sql(
            text("""
                SELECT incident_date, toc, ia
                FROM raw_ambulance_incidents
            """),
            connection
        )

    toc = pd.to_timedelta(
        df["toc"].str.strip(),
        errors="coerce"
    )

    ia = pd.to_timedelta(
        df["ia"].str.strip(),
        errors="coerce"
    )

    valid_clock = (
        toc.ge(pd.Timedelta(0))
        & toc.lt(pd.Timedelta(days=1))
        & ia.ge(pd.Timedelta(0))
        & ia.lt(pd.Timedelta(days=1))
    )

    minutes = (
        (ia - toc).dt.total_seconds() / 60
    ).where(valid_clock)

    midnight = minutes.lt(0)

    reconstructed = minutes.where(
        ~midnight,
        minutes + 1440
    )

    df["date"] = pd.to_datetime(
        df["incident_date"],
        format="%d/%m/%Y"
    )

    df["response_minutes"] = reconstructed

    df["possible_midnight"] = midnight

    results = []
    daily_results = []

    scenarios = [
        ("Baseline_24h", 1440, False),
        ("Maximum_12h", 720, False),
        ("Maximum_6h", 360, False),
        ("Maximum_4h", 240, False),
        ("Exclude_midnight", 1440, True)
    ]

    for name, maximum, exclude_midnight in scenarios:

        valid = (
            df["response_minutes"].ge(0)
            & df["response_minutes"].le(maximum)
        )

        if exclude_midnight:
            valid = valid & ~df["possible_midnight"]

        clean = df.loc[valid].copy()

        clean["long_wait"] = (
            clean["response_minutes"] > 60
        )

        result = {
            "scenario": name,
            "maximum_minutes": maximum,
            "valid_records": len(clean),
            "excluded_records": len(df) - len(clean),
            "mean_response": float(
                clean["response_minutes"].mean()
            ),
            "median_response": float(
                clean["response_minutes"].median()
            ),
            "long_wait_count": int(
                clean["long_wait"].sum()
            ),
            "long_wait_pct": float(
                clean["long_wait"].mean() * 100
            )
        }

        results.append(result)

        daily = clean.groupby("date").agg(
            mean_response=("response_minutes", "mean"),
            long_wait_pct=("long_wait", "mean"),
            valid_calls=("long_wait", "size")
        ).reset_index()

        daily["long_wait_pct"] *= 100
        daily["scenario"] = name

        daily_results.append(daily)

    report = pd.DataFrame(results)

    report.to_csv(
        config.TAB_DIR
        / "response_threshold_sensitivity.csv",
        index=False
    )

    daily_report = pd.concat(
        daily_results,
        ignore_index=True
    )

    print(report.round(4).to_string(index=False))

    return report, daily_report

def threshold_regression(daily, scenarios):

    print("\n4. THRESHOLD REGRESSION SENSITIVITY")

    controls = (
        "C(year) + C(month) + C(weekday)"
        " + total_calls"
    )

    context = daily[[
        "date",
        "year",
        "month",
        "weekday",
        "total_calls",
        "previous_trolleys_100"
    ]]

    results = []

    for name, group in scenarios.groupby("scenario"):

        sample = group.merge(
            context,
            on="date",
            validate="one_to_one"
        ).sort_values("date")

        for outcome in [
            "mean_response",
            "long_wait_pct"
        ]:

            results.append(
                fit_model(
                    sample,
                    outcome,
                    "previous_trolleys_100",
                    controls,
                    name
                )
            )

    report = pd.DataFrame(results)

    report.to_csv(
        config.TAB_DIR
        / "threshold_regression_sensitivity.csv",
        index=False
    )

    return report

def adjusted_save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            config.FIG_DIR
            / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

    print("Saved figure:", name)

def create_regression_figures(report):

    print("\n5. REGRESSION FIGURES")

    for outcome in [
        "mean_response",
        "long_wait_pct"
    ]:

        subset = report[
            (report["outcome"] == outcome)
            & (
                report["exposure"]
                == "previous_trolleys_100"
            )
        ].copy()

        subset = subset.reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(10, 5))

        y = np.arange(len(subset))

        errors = np.vstack([
            subset["coefficient"] - subset["ci_lower"],
            subset["ci_upper"] - subset["coefficient"]
        ])

        ax.errorbar(
            subset["coefficient"],
            y,
            xerr=errors,
            fmt="o",
            capsize=5
        )

        ax.axvline(
            0,
            linestyle="--",
            color="grey"
        )

        ax.set_yticks(y)
        ax.set_yticklabels(subset["model"])
        ax.invert_yaxis()

        ax.set_title(
            "Adjusted Association with "
            "Previous-Day Hospital Congestion"
        )

        unit = (
            "minutes"
            if outcome == "mean_response"
            else "percentage points"
        )

        ax.set_xlabel(
            f"Estimated change ({unit}) "
            "per 100 additional trolley patients"
        )

        ax.grid(axis="x", alpha=0.2)

        adjusted_save_figure(
            fig,
            f"adjusted_regression_{outcome}"
        )

def create_sensitivity_figure(report):

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        report["scenario"],
        report["long_wait_pct"]
    )

    ax.set_xlabel(
        "Responses exceeding 60 minutes (%)"
    )

    ax.set_title(
        "Sensitivity to Response-Time "
        "Reconstruction and Filtering"
    )

    ax.invert_yaxis()

    adjusted_save_figure(
        fig,
        "response_threshold_sensitivity"
    )

def adjusted_analysis():

    print("=" * 65)
    print("STUDENT A - ADJUSTED STATISTICAL ANALYSIS")
    print("=" * 65)

    daily = load_daily_data()

    regression = adjusted_regression(daily)

    hac_sensitivity(daily)

    sensitivity, scenarios = (
        response_threshold_sensitivity()
    )

    threshold_regression(daily, scenarios)

    create_regression_figures(regression)

    create_sensitivity_figure(sensitivity)

    print("\n" + "=" * 65)
    print("ADJUSTED ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 65)


# ============================================================================
# Run every step in order
# ============================================================================

STEPS = [
    ("Database validation", validate_database),
    ("Database ER diagram", generate_erd),
    ("Exploratory trends", raw_trends),
    ("Statistical missingness analysis", analyse_missingness),
    ("Hospital congestion analysis", hospital_analysis),
    ("Adjusted regression and sensitivity", adjusted_analysis),
]


def main():
    for label, step in STEPS:
        print("\n" + "=" * 65, flush=True)
        print("STEP:", label, flush=True)
        print("=" * 65, flush=True)
        # each step starts from matplotlib's default settings, as it did as a separate script
        with plt.rc_context():
            step()
        plt.close("all")


if __name__ == "__main__":
    main()
