
"""
Student A - Temporal Coverage and Schema Mapping
Project: Ambulance Response Times in Dublin
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "tables"

MANIFEST = OUTPUT / "source_manifest.csv"

HEADER_MAPPING = {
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


def main():

    manifest = pd.read_csv(MANIFEST)

    coverage = []
    mappings = []
    quality = []

    print("=" * 60)
    print("TEMPORAL COVERAGE AND HEADER MAPPING")
    print("=" * 60)

    for _, resource in manifest.iterrows():

        service = resource["service"]
        period = resource["period"]
        path = ROOT / resource["local_path"]

        df = pd.read_csv(
            path,
            dtype=str,
            encoding="utf-8-sig",
            keep_default_na=False
        )

        rename = {}

        for original in df.columns:

            normalized = " ".join(
                original.strip().lower().split()
            )

            mapped = HEADER_MAPPING.get(normalized)

            if mapped is None:
                raise ValueError(
                    f"Unknown column: {original}"
                )

            rename[original] = mapped

            mappings.append({
                "service": service,
                "period": period,
                "filename": path.name,
                "original_header": original,
                "standard_header": mapped
            })

        df = df.rename(columns=rename)

        if df.columns.duplicated().any():
            raise ValueError(
                f"Duplicate mapped columns: {path.name}"
            )

        if "cd" not in df.columns:

            df["cd"] = pd.NA

            mappings.append({
                "service": service,
                "period": period,
                "filename": path.name,
                "original_header": "",
                "standard_header": "cd",
                "note": "Structurally absent in source"
            })

        dates = pd.to_datetime(
            df["incident_date"].str.strip(),
            format="%d/%m/%Y",
            errors="coerce"
        )

        invalid_dates = int(dates.isna().sum())

        years = [int(y) for y in period.split("-")]

        outside_period = int(
            (
                dates.notna()
                & ~dates.dt.year.between(
                    min(years), max(years)
                )
            ).sum()
        )

        print("\nFILE:", path.name)
        print("Rows:", len(df))
        print("First date:", dates.min())
        print("Last date:", dates.max())
        print("Invalid dates:", invalid_dates)
        print("Outside expected period:", outside_period)

        for year, count in (
            dates.dt.year.value_counts().sort_index().items()
        ):

            coverage.append({
                "service": service,
                "year": int(year),
                "records": int(count)
            })

        quality.append({
            "service": service,
            "period": period,
            "filename": path.name,
            "rows": len(df),
            "first_date": dates.min(),
            "last_date": dates.max(),
            "invalid_dates": invalid_dates,
            "outside_expected_period": outside_period,
            "duplicate_source_ids": int(
                df["source_id"].duplicated().sum()
            ),
            "unique_stations": df["station_name"].nunique()
        })

    annual = (
        pd.DataFrame(coverage)
        .groupby(["year", "service"])["records"]
        .sum()
        .unstack()
        .reindex(range(2016, 2026))
        .astype("Int64")
    )

    annual.index.name = "year"

    annual.to_csv(
        OUTPUT / "annual_data_coverage.csv"
    )

    pd.DataFrame(mappings).to_csv(
        OUTPUT / "header_mapping.csv",
        index=False
    )

    pd.DataFrame(quality).to_csv(
        OUTPUT / "temporal_quality_report.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("ANNUAL DATA COVERAGE")
    print("=" * 60)

    print(annual.to_string())

    print("\nGenerated files:")
    print("annual_data_coverage.csv")
    print("header_mapping.csv")
    print("temporal_quality_report.csv")

    print("\nCoverage inspection completed.")


if __name__ == "__main__":
    main()
