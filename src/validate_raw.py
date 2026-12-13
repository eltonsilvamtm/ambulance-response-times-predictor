
"""
Student A - Raw Data Inventory and Validation
Project: Ambulance Response Times in Dublin

Inspect raw CSV files without modifying their contents.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "outputs" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_FILE = OUTPUT_DIR / "source_manifest.csv"


def calculate_sha256(path):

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


def main():

    manifest = pd.read_csv(
        MANIFEST_FILE,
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

            actual_hash = calculate_sha256(path)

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
        OUTPUT_DIR / "raw_data_inventory.csv",
        index=False
    )

    pd.DataFrame(column_inventory).to_csv(
        OUTPUT_DIR / "raw_column_inventory.csv",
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


if __name__ == "__main__":
    main()
