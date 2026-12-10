
"""
Student A - Statistical Missingness Analysis

Investigate associations between missing arrival
timestamps and observed incident characteristics.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency
from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


engine = create_engine(config.DB_URL)


def load_data():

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


def main():

    print("=" * 60)
    print("STATISTICAL MISSINGNESS ANALYSIS")
    print("=" * 60)

    df = load_data()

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


if __name__ == "__main__":
    main()
