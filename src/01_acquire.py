"""
Student A - Data Acquisition
Project: Ambulance Response Times in Dublin

Downloads the four public datasets for 2016-2025, records their provenance
and checks the raw files. The steps run in this order:

1. Source discovery: inspect the DFB open-data catalogue on Smart Dublin.
2. DFB data acquisition: download the ambulance and fire files and record
   their SHA-256 hashes in source_manifest.csv.
3. Raw data validation: inventory and checks of the raw CSV files.
4. Temporal coverage and header mapping: years covered by each file and
   the mapping of the published column names.
5. Hospital trolley acquisition: CSO table KTA02 through the PxStat API.
6. Hospital trolley preparation: one row per day and measure.
7. Historical weather acquisition: hourly Dublin weather from Open-Meteo.

Usage:
    python src/01_acquire.py
"""

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests



# ============================================================================
# Source discovery
# Student A - Data Source Discovery
# Project: Ambulance Response Times in Dublin
# Inspect the official Dublin Fire Brigade
# and Ambulance open data catalogue.
# ============================================================================

SOURCES_API_URL = (
    "https://data.smartdublin.ie/api/3/action/package_show"
)

PARAMS = {
    "id": "fire-brigade-and-ambulance"
}

ROOT_DIR = Path(__file__).resolve().parents[1]

SOURCES_OUTPUT_DIR = ROOT_DIR / "outputs" / "tables"

SOURCES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_sources():

    response = requests.get(
        SOURCES_API_URL,
        params=PARAMS,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("success"):
        raise RuntimeError("Catalogue API request failed")

    dataset = data["result"]
    resources = dataset["resources"]

    print("=" * 60)
    print("DUBLIN FIRE BRIGADE DATA SOURCE INSPECTION")
    print("=" * 60)

    print("Title:", dataset.get("title"))
    print("Licence:", dataset.get("license_title"))
    print("Licence URL:", dataset.get("license_url"))
    print("Total resources:", len(resources))

    for index, resource in enumerate(resources, start=1):

        print("\n" + "-" * 60)
        print("Resource:", index)
        print("Name:", resource.get("name"))
        print("Format:", resource.get("format"))
        print("URL:", resource.get("url"))
        print("Last modified:", resource.get("last_modified"))

    # Save source metadata for reproducibility

    metadata = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": response.url,
        "catalogue_response": data
    }

    output_file = SOURCES_OUTPUT_DIR / "source_catalogue.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("Catalogue inspection completed.")
    print("Metadata saved to:", output_file)


# ============================================================================
# DFB data acquisition
# Student A - Data Acquisition
# Project: Ambulance Response Times in Dublin
# Download the selected Dublin Fire Brigade datasets
# for the 2016-2025 study period and record provenance.
# ============================================================================

DFB_RAW_DIR = ROOT_DIR / "data" / "raw"

DFB_OUTPUT_DIR = ROOT_DIR / "outputs" / "tables"

CATALOGUE_FILE = DFB_OUTPUT_DIR / "source_catalogue.json"

DFB_MANIFEST_FILE = DFB_OUTPUT_DIR / "source_manifest.csv"

DFB_RAW_DIR.mkdir(parents=True, exist_ok=True)

DFB_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Selected resources: resource ID, service and period

SELECTED_RESOURCES = {
    "05fef549-4106-4636-bfa8-b3c963d1e25b":
        ("ambulance", "2025"),

    "6f5e2a50-fb46-4fc7-9471-a7b044b07724":
        ("fire", "2025"),

    "bd5f1a2e-c7ae-4e60-b60e-7f78461f9528":
        ("ambulance", "2024"),

    "39a5d6b0-b381-41bb-96c9-d7e6d234e58b":
        ("ambulance", "2023"),

    "1843a0f3-3b2f-4423-afe3-46f53ed1e511":
        ("fire", "2023"),

    "b3e64cff-b0d4-441e-b10a-f3ba6b0c155d":
        ("ambulance", "2020-2022"),

    "f3a6502d-53a2-461b-9890-91feb1d89700":
        ("fire", "2020-2022"),

    "c4d751d2-eb5e-4d36-9cd0-18aedaf035e9":
        ("ambulance", "2018-2019"),

    "0f5a8c36-6b7e-402a-935b-d932ae078bd8":
        ("fire", "2018-2019"),

    "3f12aaba-61da-4774-850b-9da0295f349d":
        ("ambulance", "2016-2017"),

    "3a62f5fa-3b50-47c6-955c-65cbffa52db2":
        ("fire", "2016-2017")
}

# Calculate a file checksum

def dfb_calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()

# Download a file safely

def download_file(url, destination):

    temporary_file = destination.with_suffix(".part")

    try:

        with requests.get(
            url,
            stream=True,
            timeout=(30, 120)
        ) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if "text/html" in content_type:
                raise ValueError(
                    "HTML received instead of CSV"
                )

            with temporary_file.open("wb") as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)

        if temporary_file.stat().st_size == 0:
            raise ValueError("Downloaded file is empty")

        temporary_file.replace(destination)

    finally:

        if temporary_file.exists():
            temporary_file.unlink()

# Main acquisition process

def download_dfb_files():

    print("=" * 60)
    print("STUDENT A - DATA ACQUISITION")
    print("=" * 60)

    with CATALOGUE_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    dataset = metadata["catalogue_response"]["result"]

    resources = {
        resource["id"]: resource
        for resource in dataset["resources"]
    }

    previous_records = {}

    if DFB_MANIFEST_FILE.exists():

        with DFB_MANIFEST_FILE.open(
            "r", encoding="utf-8", newline=""
        ) as file:

            previous_records = {
                row["resource_id"]: row
                for row in csv.DictReader(file)
            }

    manifest = []
    successful = 0
    failed = 0

    for resource_id, selection in (
        SELECTED_RESOURCES.items()
    ):

        service, period = selection

        record = {
            "resource_id": resource_id,
            "service": service,
            "period": period,
            "resource_name": "",
            "source_url": "",
            "source_last_modified": "",
            "licence": dataset.get("license_title") or "",
            "local_path": "",
            "file_size_bytes": "",
            "sha256": "",
            "downloaded_at_utc": "",
            "status": "",
            "error": ""
        }

        try:

            resource = resources[resource_id]

            url = resource["url"]

            filename = Path(
                urlparse(url).path
            ).name

            destination_dir = DFB_RAW_DIR / service

            destination_dir.mkdir(
                parents=True, exist_ok=True
            )

            destination = destination_dir / filename

            record.update({
                "resource_name": resource["name"],
                "source_url": url,
                "source_last_modified":
                    resource.get("last_modified") or "",
                "local_path": str(
                    destination.relative_to(ROOT_DIR)
                )
            })

            print(f"\nProcessing: {service} {period}")

            previous = previous_records.get(
                resource_id, {}
            )

            if destination.exists():

                current_hash = dfb_calculate_sha256(
                    destination
                )

                if (
                    previous.get("sha256") == current_hash
                    and previous.get("source_url") == url
                    and previous.get("source_last_modified")
                    == record["source_last_modified"]
                ):

                    record["status"] = "verified_existing"

                    record["downloaded_at_utc"] = (
                        previous["downloaded_at_utc"]
                    )

                    print("Existing file verified.")

                else:

                    raise RuntimeError(
                        "Existing file cannot be verified. "
                        "Review before replacing it."
                    )

            else:

                download_file(url, destination)

                record["status"] = "downloaded"

                record["downloaded_at_utc"] = (
                    datetime.now(timezone.utc).isoformat()
                )

                print("Download successful.")

            record["file_size_bytes"] = (
                destination.stat().st_size
            )

            record["sha256"] = dfb_calculate_sha256(
                destination
            )

            print(
                "Size:",
                round(
                    destination.stat().st_size / 1024 / 1024,
                    2
                ),
                "MB"
            )

            successful += 1

        except Exception as error:

            record["status"] = "failed"
            record["error"] = str(error)

            failed += 1

            print("ERROR:", error)

        manifest.append(record)

    # Save the acquisition manifest

    with DFB_MANIFEST_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(manifest[0].keys())
        )

        writer.writeheader()
        writer.writerows(manifest)

    print("\n" + "=" * 60)
    print("DATA ACQUISITION SUMMARY")
    print("=" * 60)

    print("Selected resources:", len(SELECTED_RESOURCES))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Manifest saved to:", DFB_MANIFEST_FILE)

    if failed:
        raise SystemExit(1)

    print("Data acquisition completed successfully.")


# ============================================================================
# Raw data validation
# Student A - Raw Data Inventory and Validation
# Project: Ambulance Response Times in Dublin
# Inspect raw CSV files without modifying their contents.
# ============================================================================

RAWCHECK_RAW_DIR = ROOT_DIR / "data" / "raw"

RAWCHECK_OUTPUT_DIR = ROOT_DIR / "outputs" / "tables"

RAWCHECK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RAWCHECK_MANIFEST_FILE = RAWCHECK_OUTPUT_DIR / "source_manifest.csv"

def rawcheck_calculate_sha256(path):

    checksum = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            checksum.update(chunk)

    return checksum.hexdigest()

def read_csv_file(path):

    for encoding in ["utf-8-sig", "cp1252"]:

        try:
            df = pd.read_csv(
                path,
                encoding=encoding,
                dtype=str,
                keep_default_na=False
            )

            return df, encoding

        except UnicodeDecodeError:
            continue

    raise ValueError("Unable to decode CSV file")

def validate_raw_files():

    manifest = pd.read_csv(
        RAWCHECK_MANIFEST_FILE,
        dtype=str,
        keep_default_na=False
    )

    inventory = []
    column_inventory = []
    totals = {"ambulance": 0, "fire": 0}
    failures = 0

    print("=" * 70)
    print("STUDENT A - RAW DATA VALIDATION")
    print("=" * 70)

    for _, resource in manifest.iterrows():

        service = resource["service"]
        period = resource["period"]
        path = ROOT_DIR / resource["local_path"]

        print("\n" + "=" * 70)
        print("SERVICE:", service)
        print("PERIOD:", period)
        print("FILE:", path.name)

        try:

            if resource["status"] not in [
                "downloaded", "verified_existing"
            ]:
                raise ValueError("Unsuccessful acquisition")

            if not path.is_file():
                raise FileNotFoundError(path)

            actual_hash = rawcheck_calculate_sha256(path)

            if actual_hash != resource["sha256"]:
                raise ValueError("SHA-256 mismatch")

            df, encoding = read_csv_file(path)

            if df.empty or len(df.columns) < 2:
                raise ValueError(
                    "Empty or unexpected CSV structure"
                )

            rows, columns = df.shape

            missing = df.apply(
                lambda col: col.str.strip().eq("")
            )

            duplicate_rows = int(
                df.duplicated().sum()
            )

            totals[service] += rows

            print("Encoding:", encoding)
            print("Rows:", rows)
            print("Columns:", columns)
            print("SHA-256: VERIFIED")
            print("Exact duplicate rows:", duplicate_rows)
            print("Empty cells:", int(missing.sum().sum()))

            print("\nCOLUMN NAMES:")

            for column in df.columns:
                print(" -", column)

            print("\nFIRST TWO RECORDS:")
            print(df.head(2).to_string(index=False))

            inventory.append({
                "service": service,
                "period": period,
                "filename": path.name,
                "rows": rows,
                "columns": columns,
                "encoding": encoding,
                "duplicate_rows": duplicate_rows,
                "empty_cells": int(missing.sum().sum()),
                "sha256_verified": True,
                "column_names": json.dumps(
                    df.columns.tolist()
                ),
                "status": "validated"
            })

            for position, column in enumerate(
                df.columns, start=1
            ):

                missing_count = int(
                    missing[column].sum()
                )

                column_inventory.append({
                    "service": service,
                    "period": period,
                    "filename": path.name,
                    "column_position": position,
                    "column_name": column,
                    "rows": rows,
                    "empty_values": missing_count,
                    "empty_percentage": round(
                        missing_count / rows * 100, 4
                    ),
                    "distinct_nonempty_values": int(
                        df.loc[
                            ~missing[column], column
                        ].nunique()
                    )
                })

        except Exception as error:

            failures += 1

            print("VALIDATION ERROR:", error)

            inventory.append({
                "service": service,
                "period": period,
                "filename": path.name,
                "status": "failed",
                "error": str(error)
            })

    pd.DataFrame(inventory).to_csv(
        RAWCHECK_OUTPUT_DIR / "raw_data_inventory.csv",
        index=False
    )

    pd.DataFrame(column_inventory).to_csv(
        RAWCHECK_OUTPUT_DIR / "raw_column_inventory.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 70)

    print("Ambulance records:", totals["ambulance"])
    print("Fire records:", totals["fire"])
    print("Total records:", sum(totals.values()))
    print("Validation failures:", failures)

    print("\nGenerated files:")
    print("raw_data_inventory.csv")
    print("raw_column_inventory.csv")

    if failures:
        raise SystemExit(1)

    print("\nRaw data validation completed successfully.")


# ============================================================================
# Temporal coverage and header mapping
# Student A - Temporal Coverage and Schema Mapping
# Project: Ambulance Response Times in Dublin
# ============================================================================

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

def check_coverage():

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


# ============================================================================
# Hospital trolley acquisition
# Student A - Hospital Trolley Data Discovery
# Project: Ambulance Response Times in Dublin
# Retrieve and inspect the CSO KTA02 dataset
# using the official PxStat API.
# ============================================================================

TROLLEY_RAW_DIR = ROOT / "data" / "raw" / "trolleys"

TROLLEY_OUTPUT_DIR = ROOT / "outputs" / "tables"

TROLLEY_RAW_DIR.mkdir(parents=True, exist_ok=True)

TROLLEY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TROLLEY_API_URL = (
    "https://ws.cso.ie/public/api.restful/"
    "PxStat.Data.Cube_API.ReadDataset/"
    "KTA02/JSON-stat/2.0/en"
)

def inspect_trolleys():

    print("=" * 60)
    print("CSO HOSPITAL TROLLEY DATA DISCOVERY")
    print("=" * 60)

    response = requests.get(
        TROLLEY_API_URL,
        timeout=(30, 180)
    )

    response.raise_for_status()

    data = response.json()

    if data.get("class") != "dataset":
        raise ValueError(
            "Unexpected JSON-stat response"
        )

    print("Dataset:", data.get("label"))
    print("Source:", data.get("source"))
    print("Updated:", data.get("updated"))
    print("Dimensions:", data.get("id"))
    print("Dimension sizes:", data.get("size"))

    raw_file = TROLLEY_RAW_DIR / "KTA02_original.json"

    raw_file.write_bytes(response.content)

    inventory = []

    for dimension_id in data["id"]:

        dimension = data["dimension"][dimension_id]

        categories = dimension.get("category", {})
        labels = categories.get("label", {})
        index = categories.get("index", {})

        print("\n" + "-" * 60)

        print("Dimension ID:", dimension_id)
        print("Label:", dimension.get("label"))
        print("Categories:", len(index))

        if isinstance(index, dict):
            codes = sorted(index, key=index.get)
        else:
            codes = list(index)

        if len(codes) <= 30:
            selected = codes
        else:
            selected = codes[:5] + codes[-5:]

        print("Category examples:")

        for code in selected:

            print(
                code,
                ":",
                labels.get(code, code)
            )

        inventory.append({
            "dimension_id": dimension_id,
            "label": dimension.get("label"),
            "category_count": len(codes),
            "categories": categories
        })

    values = data.get("value", [])

    if isinstance(values, dict):
        nonmissing = sum(
            value is not None
            for value in values.values()
        )
    else:
        nonmissing = sum(
            value is not None
            for value in values
        )

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print("Stored values:", len(values))
    print("Non-missing values:", nonmissing)

    metadata = {
        "retrieved_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "source_url": response.url,
        "dataset_label": data.get("label"),
        "source": data.get("source"),
        "updated": data.get("updated"),
        "dimensions": inventory,
        "stored_values": len(values),
        "nonmissing_values": nonmissing
    }

    output_file = (
        TROLLEY_OUTPUT_DIR / "trolley_source_inventory.json"
    )

    with output_file.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nRaw data saved to:", raw_file)
    print("Metadata saved to:", output_file)

    print("\nCSO source inspection completed.")


# ============================================================================
# Hospital trolley preparation
# Student A - Hospital Trolley Data Preparation
# Project: Ambulance Response Times in Dublin
# Convert CSO JSON-stat data into a daily table
# while preserving the original source file.
# ============================================================================

RAW_FILE = (
    ROOT / "data" / "raw" / "trolleys"
    / "KTA02_original.json"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

def category_codes(data, dimension_id):

    category = data["dimension"][dimension_id]["category"]

    index = category["index"]

    if isinstance(index, dict):
        return sorted(index, key=index.get)

    return list(index)

def prepare_trolleys():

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


# ============================================================================
# Historical weather acquisition
# Student A - Historical Weather Data Acquisition
# Project: Ambulance Response Times in Dublin
# Download hourly historical weather data
# from the Open-Meteo Historical Weather API.
# ============================================================================

WEATHER_RAW_DIR = ROOT / "data" / "raw" / "weather"

WEATHER_RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT.mkdir(parents=True, exist_ok=True)

WEATHER_API_URL = "https://archive-api.open-meteo.com/v1/archive"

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

def download_weather():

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

    raw_file = WEATHER_RAW_DIR / "dublin_weather_original.json"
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

    elif raw_file.exists():

        raise RuntimeError(
            "Incomplete existing weather files. "
            "Review before downloading again."
        )

    else:

        print("\nDownloading weather data...")

        response = requests.get(
            WEATHER_API_URL,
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


# ============================================================================
# Run every step in order
# ============================================================================

STEPS = [
    ("Source discovery", inspect_sources),
    ("DFB data acquisition", download_dfb_files),
    ("Raw data validation", validate_raw_files),
    ("Temporal coverage and header mapping", check_coverage),
    ("Hospital trolley acquisition", inspect_trolleys),
    ("Hospital trolley preparation", prepare_trolleys),
    ("Historical weather acquisition", download_weather),
]


def main():
    for label, step in STEPS:
        print("\n" + "=" * 65, flush=True)
        print("STEP:", label, flush=True)
        print("=" * 65, flush=True)
        step()


if __name__ == "__main__":
    main()
