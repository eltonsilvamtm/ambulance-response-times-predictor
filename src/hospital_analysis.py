
"""
Student A - Preliminary Hospital Congestion Analysis

Investigate associations between national hospital
trolley counts and Dublin ambulance response times.

This is exploratory analysis, not causal inference.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr
from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


engine = create_engine(config.DB_URL)

# Preliminary quality threshold.
MAX_RESPONSE_MINUTES = 1440


def load_data():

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


def save_figure(fig, name):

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

    save_figure(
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

    save_figure(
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

    save_figure(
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

    save_figure(
        fig,
        "preliminary_annual_long_wait"
    )


def main():

    print("=" * 65)
    print("STUDENT A - HOSPITAL CONGESTION ANALYSIS")
    print("=" * 65)

    ambulance, trolleys = load_data()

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


if __name__ == "__main__":
    main()
