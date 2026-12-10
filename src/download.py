
"""
Student A - Data Acquisition
Project: Ambulance Response Times in Dublin

Download the selected Dublin Fire Brigade datasets
for the 2016-2025 study period and record provenance.
"""

import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests


# Project directories

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "outputs" / "tables"

CATALOGUE_FILE = OUTPUT_DIR / "source_catalogue.json"
MANIFEST_FILE = OUTPUT_DIR / "source_manifest.csv"

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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

def calculate_sha256(file_path):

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

def main():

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

    if MANIFEST_FILE.exists():

        with MANIFEST_FILE.open(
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

            destination_dir = RAW_DIR / service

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

                current_hash = calculate_sha256(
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

            record["sha256"] = calculate_sha256(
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

    with MANIFEST_FILE.open(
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
    print("Manifest saved to:", MANIFEST_FILE)

    if failed:
        raise SystemExit(1)

    print("Data acquisition completed successfully.")


if __name__ == "__main__":
    main()
