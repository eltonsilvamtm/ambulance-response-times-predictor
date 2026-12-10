
"""
Student A - Exploratory Data Analysis

Project: Ambulance Response Times in Dublin
Period: 2016-2025

Analysis:
1. Annual incident trends
2. Monthly seasonality
3. Hourly demand
4. Weekday demand
5. Missing arrival timestamps
6. National hospital congestion trends
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


engine = create_engine(config.DB_URL)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.2
})


def save_table(df, name):

    path = config.TAB_DIR / f"{name}.csv"

    df.to_csv(path, index=False)

    print("Saved table:", path.name)


def save_figure(fig, name):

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


def load_data():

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

    save_figure(fig, "raw_trend_annual")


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

    save_figure(fig, "raw_trend_monthly")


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

    save_figure(fig, "raw_trend_hourly")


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

    save_figure(fig, "raw_trend_weekday")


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

            save_figure(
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

    save_figure(fig, "raw_trolley_annual")


def main():

    print("=" * 65)
    print("STUDENT A - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    ambulance, fire, trolleys = load_data()

    annual_trends(ambulance, fire)
    monthly_trends(ambulance)
    hourly_trends(ambulance)
    weekday_trends(ambulance)
    missingness_analysis(ambulance)
    trolley_trends(trolleys)

    print("\n" + "=" * 65)
    print("EXPLORATORY ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
