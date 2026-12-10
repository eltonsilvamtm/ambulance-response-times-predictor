
"""
Student A - Reproducible Research Pipeline

Project: Ambulance Response Times in Dublin
Study period: 2016-2025

Usage:
    python run_student_a.py
    python run_student_a.py --analysis-only

The existing database is protected from
accidental overwriting.
"""

import argparse
import csv
import subprocess
import sys
import time

from datetime import datetime, timezone

import config


ACQUISITION_STEPS = [

    ("Source discovery",
     "src/inspect_sources.py"),

    ("DFB data acquisition",
     "src/download.py"),

    ("Raw data validation",
     "src/validate_raw.py"),

    ("Temporal coverage and header mapping",
     "src/check_coverage.py"),

    ("Hospital trolley acquisition",
     "src/inspect_trolleys.py"),

    ("Hospital trolley preparation",
     "src/prepare_trolleys.py"),

    ("Historical weather acquisition",
     "src/download_weather.py"),

    ("Database ingestion",
     "src/ingest.py")
]


ANALYSIS_STEPS = [

    ("Database validation",
     "src/validate_db.py"),

    ("Database ER diagram",
     "src/generate_erd.py"),

    ("Exploratory trend analysis",
     "src/raw_trends.py"),

    ("Statistical missingness analysis",
     "src/missingness_analysis.py"),

    ("Hospital congestion analysis",
     "src/hospital_analysis.py"),

    ("Adjusted regression and sensitivity",
     "src/adjusted_analysis.py")
]


def save_runtime(results):

    path = (
        config.TAB_DIR
        / "student_a_runtime.csv"
    )

    fields = [
        "step",
        "script",
        "started_at_utc",
        "duration_seconds",
        "status",
        "return_code"
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(results)


def run_step(name, script, results):

    print("\n" + "=" * 65, flush=True)
    print("STEP:", name, flush=True)
    print("SCRIPT:", script, flush=True)
    print("=" * 65, flush=True)

    started = datetime.now(
        timezone.utc
    ).isoformat()

    start = time.perf_counter()

    process = subprocess.run(
        [sys.executable, script],
        cwd=config.ROOT
    )

    elapsed = time.perf_counter() - start

    status = (
        "PASS"
        if process.returncode == 0
        else "FAIL"
    )

    results.append({
        "step": name,
        "script": script,
        "started_at_utc": started,
        "duration_seconds": round(elapsed, 3),
        "status": status,
        "return_code": process.returncode
    })

    save_runtime(results)

    print("\nSTATUS:", status)
    print("RUNTIME:", round(elapsed, 2), "seconds")

    if process.returncode != 0:

        raise SystemExit(
            f"Pipeline stopped: {name}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="Student A Research Pipeline"
    )

    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Use the existing database and raw files."
    )

    args = parser.parse_args()

    print("=" * 65)
    print("STUDENT A - RESEARCH PIPELINE")
    print("=" * 65)

    print("Python:", sys.version)
    print("Project root:", config.ROOT)
    print("Database:", config.DB_PATH)

    if args.analysis_only:

        if not config.DB_PATH.exists():

            raise SystemExit(
                "Existing database not found."
            )

        steps = ANALYSIS_STEPS

        print("Mode: ANALYSIS ONLY")

    else:

        if config.DB_PATH.exists():

            raise SystemExit(
                "Database already exists. "
                "Use --analysis-only to protect it."
            )

        steps = (
            ACQUISITION_STEPS
            + ANALYSIS_STEPS
        )

        print("Mode: FULL PIPELINE")

    for name, script in steps:

        if not (config.ROOT / script).is_file():

            raise SystemExit(
                f"Missing script: {script}"
            )

    results = []

    start = time.perf_counter()

    for name, script in steps:

        run_step(name, script, results)

    total = time.perf_counter() - start

    print("\n" + "=" * 65)
    print("STUDENT A PIPELINE COMPLETED")
    print("=" * 65)

    print("Successful steps:", len(results))

    print(
        "Total runtime:",
        round(total, 2),
        "seconds"
    )

    print(
        "Runtime report:",
        config.TAB_DIR / "student_a_runtime.csv"
    )


if __name__ == "__main__":
    main()
