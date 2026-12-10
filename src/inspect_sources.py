
"""
Student A - Data Source Discovery
Project: Ambulance Response Times in Dublin

Inspect the official Dublin Fire Brigade
and Ambulance open data catalogue.
"""

import json
from pathlib import Path
from datetime import datetime, timezone

import requests


API_URL = (
    "https://data.smartdublin.ie/api/3/action/package_show"
)

PARAMS = {
    "id": "fire-brigade-and-ambulance"
}

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

response = requests.get(
    API_URL,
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

output_file = OUTPUT_DIR / "source_catalogue.json"

with output_file.open("w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)

print("\n" + "=" * 60)
print("Catalogue inspection completed.")
print("Metadata saved to:", output_file)
