
"""
Student A - Hospital Trolley Data Preparation
Project: Ambulance Response Times in Dublin

Convert CSO JSON-stat data into a daily table
while preserving the original source file.
"""

from pathlib import Path
import hashlib
import json
import math

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = (
    ROOT / "data" / "raw" / "trolleys"
    / "KTA02_original.json"
)

OUTPUT = ROOT / "outputs" / "tables"

OUTPUT.mkdir(parents=True, exist_ok=True)


def category_codes(data, dimension_id):

    category = data["dimension"][dimension_id]["category"]

    index = category["index"]

    if isinstance(index, dict):
        return sorted(index, key=index.get)

    return list(index)


def main():

    print("=" * 60)
    print("HOSPITAL TROLLEY DATA PREPARATION")
    print("=" * 60)

    with RAW_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    expected_dimensions = [
        "STATISTIC",
        "TLIST(D1)",
        "C03789V04537"
    ]

    if data["id"] != expected_dimensions:
        raise ValueError("Unexpected dimension order")

    statistics = category_codes(data, "STATISTIC")
    days = category_codes(data, "TLIST(D1)")
    regions = category_codes(data, "C03789V04537")

    if regions != ["IE0"]:
        raise ValueError("Unexpected geographical coverage")

    if set(statistics) != {"KTA02C01", "KTA02C02"}:
        raise ValueError("Unexpected statistics")

    values = data["value"]

    expected_size = math.prod(data["size"])

    if isinstance(values, list):

        if len(values) != expected_size:
            raise ValueError("Unexpected number of values")

    def get_value(position):

        if isinstance(values, dict):
            return values.get(str(position))

        return values[position]

    records = []

    for day_index, day_code in enumerate(days):

        record = {
            "date": day_code,
            "region_code": "IE0"
        }

        for stat_index, stat_code in enumerate(statistics):

            position = (
                stat_index * len(days) + day_index
            ) * len(regions)

            value = get_value(position)

            if stat_code == "KTA02C01":
                record["trolley_count"] = value

            elif stat_code == "KTA02C02":
                record["trolley_moving_avg_30d"] = value

        records.append(record)

    df = pd.DataFrame(records)

    df["date"] = pd.to_datetime(
        df["date"],
        format="%YM%mD%d",
        errors="raise"
    )

    df = df.sort_values("date").reset_index(drop=True)

    expected_dates = pd.date_range(
        "2016-01-01",
        "2025-12-31",
        freq="D"
    )

    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates")

    missing_dates = expected_dates.difference(df["date"])
    extra_dates = pd.DatetimeIndex(
        df["date"]
    ).difference(expected_dates)

    if len(missing_dates) or len(extra_dates):
        raise ValueError("Unexpected date coverage")

    numeric_columns = [
        "trolley_count",
        "trolley_moving_avg_30d"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if df[column].isna().any():
            raise ValueError(f"Missing values: {column}")

        if not df[column].map(math.isfinite).all():
            raise ValueError(f"Non-finite values: {column}")

        if (df[column] < 0).any():
            raise ValueError(f"Negative values: {column}")

    if (df["trolley_count"] % 1 != 0).any():
        raise ValueError("Non-integer trolley counts")

    df["trolley_count"] = df["trolley_count"].astype(int)

    output_file = OUTPUT / "hospital_trolleys_daily.csv"

    df.to_csv(
        output_file,
        index=False,
        date_format="%Y-%m-%d"
    )

    checksum = hashlib.sha256(
        RAW_FILE.read_bytes()
    ).hexdigest()

    print("Rows:", len(df))
    print("First date:", df["date"].min())
    print("Last date:", df["date"].max())
    print("Missing dates:", len(missing_dates))
    print("Duplicate dates:", df["date"].duplicated().sum())
    print("Missing values:", df.isna().sum().sum())
    print("Geographical coverage: Ireland")
    print("Original file SHA-256:", checksum)

    print("\nDESCRIPTIVE STATISTICS:")
    print(df[numeric_columns].describe().to_string())

    print("\nFIRST FIVE RECORDS:")
    print(df.head().to_string(index=False))

    print("\nANNUAL STATISTICS:")

    annual = (
        df.groupby(df["date"].dt.year)["trolley_count"]
        .agg(["count", "mean", "min", "max"])
        .round(2)
    )

    print(annual.to_string())

    annual.to_csv(
        OUTPUT / "trolley_annual_statistics.csv"
    )

    print("\nPrepared data saved to:", output_file)
    print("Hospital trolley preparation completed.")


if __name__ == "__main__":
    main()
