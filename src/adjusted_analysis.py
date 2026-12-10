
"""
Student A - Adjusted Regression and Sensitivity Analysis

Project: Ambulance Response Times in Dublin
Study period: 2016-2025

Methods:
- Ordinary Least Squares regression
- HAC (Newey-West) standard errors
- Temporal adjustment
- Missingness sensitivity analysis
- Response-time threshold sensitivity analysis

All results are exploratory and non-causal.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

import config


engine = create_engine(config.DB_URL)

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

        save_figure(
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

    save_figure(
        fig,
        "response_threshold_sensitivity"
    )


def main():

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


if __name__ == "__main__":
    main()

