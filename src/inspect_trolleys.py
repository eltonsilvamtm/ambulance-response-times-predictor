
"""
Student A - Hospital Trolley Data Discovery
Project: Ambulance Response Times in Dublin

Retrieve and inspect the CSO KTA02 dataset
using the official PxStat API.
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import requests


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "trolleys"
OUTPUT_DIR = ROOT / "outputs" / "tables"

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = (
    "https://ws.cso.ie/public/api.restful/"
    "PxStat.Data.Cube_API.ReadDataset/"
    "KTA02/JSON-stat/2.0/en"
)


def main():

    print("=" * 60)
    print("CSO HOSPITAL TROLLEY DATA DISCOVERY")
    print("=" * 60)

    response = requests.get(
        API_URL,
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

    raw_file = RAW_DIR / "KTA02_original.json"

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
        OUTPUT_DIR / "trolley_source_inventory.json"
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


if __name__ == "__main__":
    main()
