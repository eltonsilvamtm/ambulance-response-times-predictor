
"""
Student A - Historical Weather Data Acquisition
Project: Ambulance Response Times in Dublin

Download hourly historical weather data
from the Open-Meteo Historical Weather API.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "weather"
OUTPUT = ROOT / "outputs" / "tables"

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2016-01-01"
END_DATE = "2025-12-31"

LATITUDE = 53.3498
LONGITUDE = -6.2603

VARIABLES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "snow_depth",
    "weather_code",
    "surface_pressure",
    "wind_speed_10m",
    "wind_gusts_10m"
]


def main():

    print("=" * 60)
    print("HISTORICAL WEATHER DATA ACQUISITION")
    print("=" * 60)

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(VARIABLES),
        "timezone": "GMT",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "models": "era5"
    }

    raw_file = RAW_DIR / "dublin_weather_original.json"
    metadata_file = OUTPUT / "weather_source_inventory.json"

    print("Requested location: Dublin")
    print("Requested latitude:", LATITUDE)
    print("Requested longitude:", LONGITUDE)
    print("Period:", START_DATE, "to", END_DATE)
    print("Weather model: ERA5")
    print("Timezone: UTC")

    if raw_file.exists() and metadata_file.exists():

        metadata = json.loads(
            metadata_file.read_text(encoding="utf-8")
        )

        checksum = hashlib.sha256(
            raw_file.read_bytes()
        ).hexdigest()

        if checksum != metadata["sha256"]:
            raise ValueError("Existing weather file hash mismatch")

        if metadata["request_parameters"] != params:
            raise ValueError("Existing request parameters differ")

        data = json.loads(
            raw_file.read_text(encoding="utf-8")
        )

        print("Existing raw weather file verified.")

    elif raw_file.exists() or metadata_file.exists():

        raise RuntimeError(
            "Incomplete existing weather files. "
            "Review before downloading again."
        )

    else:

        print("\nDownloading weather data...")

        response = requests.get(
            API_URL,
            params=params,
            timeout=(30, 240)
        )

        response.raise_for_status()

        data = response.json()

        if data.get("error"):
            raise ValueError(data.get("reason"))

        if "hourly" not in data:
            raise ValueError("Hourly data not found")

        checksum = hashlib.sha256(
            response.content
        ).hexdigest()

        metadata = {
            "provider": "Open-Meteo",
            "weather_model": "ERA5",
            "retrieved_at_utc":
                datetime.now(timezone.utc).isoformat(),
            "source_url": response.url,
            "request_parameters": params,
            "requested_latitude": LATITUDE,
            "requested_longitude": LONGITUDE,
            "returned_latitude": data.get("latitude"),
            "returned_longitude": data.get("longitude"),
            "elevation": data.get("elevation"),
            "timezone": data.get("timezone"),
            "hourly_units": data.get("hourly_units"),
            "sha256": checksum
        }

        raw_file.write_bytes(response.content)

        metadata_file.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8"
        )

        print("Download successful.")

    df = pd.DataFrame(data["hourly"])

    expected_columns = ["time"] + VARIABLES

    missing_columns = set(expected_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[expected_columns].copy()

    df = df.rename(
        columns={"time": "timestamp_utc"}
    )

    if data.get("utc_offset_seconds") != 0:
        raise ValueError("Unexpected timezone offset")

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True,
        errors="raise"
    )

    df = df.sort_values(
        "timestamp_utc"
    ).reset_index(drop=True)

    expected_hours = pd.date_range(
        "2016-01-01 00:00",
        "2025-12-31 23:00",
        freq="h",
        tz="UTC"
    )

    missing_hours = expected_hours.difference(
        df["timestamp_utc"]
    )

    extra_hours = pd.DatetimeIndex(
        df["timestamp_utc"]
    ).difference(expected_hours)

    duplicates = int(
        df["timestamp_utc"].duplicated().sum()
    )

    print("\n" + "=" * 60)
    print("WEATHER DATA VALIDATION")
    print("=" * 60)

    print("Expected hours:", len(expected_hours))
    print("Actual rows:", len(df))
    print("First timestamp:", df["timestamp_utc"].min())
    print("Last timestamp:", df["timestamp_utc"].max())
    print("Missing hours:", len(missing_hours))
    print("Extra hours:", len(extra_hours))
    print("Duplicate timestamps:", duplicates)
    print("Returned latitude:", data.get("latitude"))
    print("Returned longitude:", data.get("longitude"))

    if len(missing_hours) or len(extra_hours) or duplicates:
        raise ValueError("Unexpected temporal coverage")

    for column in VARIABLES:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    print("\nMISSING VALUES BY COLUMN:")
    print(df.isna().sum().to_string())

    print("\nWEATHER VARIABLE UNITS:")

    for name, unit in data.get("hourly_units", {}).items():
        print(name, ":", unit)

    print("\nDESCRIPTIVE STATISTICS:")
    print(df[VARIABLES].describe().round(2).to_string())

    output_file = OUTPUT / "dublin_weather_hourly.csv"

    df.to_csv(
        output_file,
        index=False
    )

    quality = pd.DataFrame({
        "variable": VARIABLES,
        "missing_values": [
            int(df[column].isna().sum())
            for column in VARIABLES
        ],
        "missing_percentage": [
            round(df[column].isna().mean() * 100, 4)
            for column in VARIABLES
        ]
    })

    quality.to_csv(
        OUTPUT / "weather_quality_report.csv",
        index=False
    )

    print("\nFIRST FIVE RECORDS:")
    print(df.head().to_string(index=False))

    print("\nOriginal SHA-256:", checksum)
    print("Raw data saved to:", raw_file)
    print("Prepared data saved to:", output_file)
    print("Metadata saved to:", metadata_file)

    print("\nHistorical weather acquisition completed.")


if __name__ == "__main__":
    main()
