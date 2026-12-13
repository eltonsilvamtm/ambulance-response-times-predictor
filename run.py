
import argparse
import subprocess
import sys
import time

import config


# Student A: Data acquisition and database design

ACQUISITION_STEPS = [
    ("Source discovery", "src/inspect_sources.py"),
    ("DFB data acquisition", "src/download.py"),
    ("Raw data validation", "src/validate_raw.py"),
    ("Temporal coverage", "src/check_coverage.py"),
    ("Hospital trolley acquisition", "src/inspect_trolleys.py"),
    ("Hospital trolley preparation", "src/prepare_trolleys.py"),
    ("Weather acquisition", "src/download_weather.py"),
    ("Database ingestion", "src/ingest.py"),
]


# Student A: Validation and statistical analysis

ANALYSIS_STEPS = [
    ("Database validation", "src/validate_db.py"),
    ("Database ER diagram", "src/generate_erd.py"),
    ("Exploratory trends", "src/raw_trends.py"),
    ("Missingness analysis", "src/missingness_analysis.py"),
    ("Hospital congestion analysis", "src/hospital_analysis.py"),
    ("Adjusted regression", "src/adjusted_analysis.py"),
]


# Original team pipeline

TEAM_STEPS = [
    ("Data Cleaning", "src/clean.py"),
    ("Features and leakage checks", "src/features.py"),
    ("Trends and hospital analysis", "src/trends.py"),
]


# Student C: models and evaluation (needs the tables built by the team pipeline)

MODEL_STEPS = [
    ("Model input check", "src/check_input.py"),
    ("Models and experiments", "src/06_models.py"),
    ("Model figures", "src/figures_c.py"),
]


STEPS = ACQUISITION_STEPS + ANALYSIS_STEPS + TEAM_STEPS + MODEL_STEPS


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--student-a",
        action="store_true",
        help="Run Student A pipeline only."
    )

    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Use an existing database."
    )

    parser.add_argument(
        "--student-c",
        action="store_true",
        help="Run Student C steps only, on an existing database "
             "that already holds Student B's tables."
    )

    args = parser.parse_args()

    if args.student_c:

        if not config.DB_PATH.exists():
            raise SystemExit("Database not found.")

        steps = MODEL_STEPS.copy()

    elif args.analysis_only:

        if not config.DB_PATH.exists():
            raise SystemExit("Database not found.")

        steps = ANALYSIS_STEPS.copy()

    else:

        if config.DB_PATH.exists():
            raise SystemExit(
                "Database already exists. "
                "Use --analysis-only to protect it."
            )

        steps = ACQUISITION_STEPS + ANALYSIS_STEPS

    if not args.student_a and not args.student_c:
        steps += TEAM_STEPS + MODEL_STEPS

    for name, script in steps:
        if not (config.ROOT / script).is_file():
            raise SystemExit(f"Missing script: {script}")

    t0 = time.time()
    rows = []

    for name, script in steps:

        print(f"\n===== {name} ({script}) =====", flush=True)

        t = time.time()

        result = subprocess.run(
            [sys.executable, str(config.ROOT / script)],
            cwd=config.ROOT
        )

        elapsed = time.time() - t

        status = "PASS" if result.returncode == 0 else "FAIL"

        rows.append((name, elapsed, status))

        with open(config.TAB_DIR / "runtime.csv", "w") as f:

            f.write("step,seconds,status\n")

            for n, s, status_value in rows:
                f.write(f"{n},{s:.2f},{status_value}\n")

        print(f"----- {name}: {elapsed:.2f} s - {status}")

        if result.returncode != 0:
            raise SystemExit(f"Pipeline stopped: {name}")

    total = time.time() - t0

    print(f"\nAll steps finished in {total / 60:.1f} minutes")
    print(f"Successful steps: {len(rows)}")


if __name__ == "__main__":
    main()
