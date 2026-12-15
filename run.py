"""Run the pipeline in order and record how long each step took.

Usage:
    python run.py                every step; the database is rebuilt from the downloaded files
    python run.py --fresh        the same, after also deleting outputs/tables and outputs/figures
    python run.py --student-a    acquisition, ingestion and Student A's analysis
    python run.py --student-b    cleaning and features, on a database that holds the raw tables
    python run.py --student-c    models, on a database that holds Student B's tables

Downloaded files in data/raw are kept between runs.
"""
import argparse
import shutil
import subprocess
import sys
import time

import config


# Student A: data acquisition and database design (steps 1 and 2)
ACQUISITION_STEPS = [
    ("1 acquire", "src/01_acquire.py"),
    ("2 ingest", "src/02_ingest.py"),
]


# Student A: validation and statistical analysis (step 5)
ANALYSIS_STEPS = [
    ("5 data analysis", "src/05_data_analysis.py"),
]

# Student B: cleaning (step 3)
CLEANING_STEP = [
    ("unit tests: midnight rollover", "tests/test_rollover.py"),
    ("3 clean", "src/03_clean.py"),
]

# Student B: features (step 4)
FEATURES_STEP = [
    ("4 features and leakage checks", "src/04_features.py"),
    ("figures", "src/figures_data_quality.py"),
]

# Student C: models and evaluation (needs the tables built by the team pipeline)

MODEL_STEPS = [
    ("Model input check", "src/check_input.py"),
    ("6 models and evaluation", "src/06_models_evaluation.py"),
    ("Model figures", "src/figures_models.py"),
]

STEPS = ACQUISITION_STEPS + ANALYSIS_STEPS + CLEANING_STEP + FEATURES_STEP + MODEL_STEPS


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Also delete outputs/tables and outputs/figures before running every step."
    )

    parser.add_argument(
        "--student-a",
        action="store_true",
        help="Run Student A pipeline only."
    )

    parser.add_argument(
        "--student-b",
        action="store_true",
        help="Run Student B pipeline only."
    )

    parser.add_argument(
        "--student-c",
        action="store_true",
        help="Run Student C steps only, on an existing database "
             "that already holds Student B's tables."
    )

    args = parser.parse_args()

    rebuild_database = False

    if args.student_a:

        steps = ACQUISITION_STEPS + ANALYSIS_STEPS
        rebuild_database = True

    elif args.student_b:

        if not config.DB_PATH.exists():
            raise SystemExit(f"{config.DB_PATH} not found. Student B's steps read the raw tables "
                             "built by Student A: run python run.py --student-a first.")

        steps = CLEANING_STEP + FEATURES_STEP


    elif args.student_c:

        if not config.DB_PATH.exists():
            raise SystemExit(f"{config.DB_PATH} not found. Student C's steps read the tables built by "
                             "Students A and B: run python run.py --student-a and then "
                             "python run.py --student-b first, or copy Student B's database to "
                             "data/dfb.sqlite.")

        steps = MODEL_STEPS.copy()

    else:
        steps = STEPS.copy()
        rebuild_database = True

    if args.fresh and (args.student_a or args.student_b or args.student_c):
        raise SystemExit("--fresh runs every step; do not combine it with a --student option.")

    for name, script in steps:
        if not (config.ROOT / script).is_file():
            raise SystemExit(f"Missing script: {script}")

    # 02_ingest.py appends to the raw tables, so a run that includes it must start
    # from an empty database; the downloaded files are kept.
    if rebuild_database and config.DB_PATH.exists():
        config.DB_PATH.unlink()
        print(f"Removed {config.DB_PATH} so the raw tables are loaded once.")

    if args.fresh:
        for folder in (config.TAB_DIR, config.FIG_DIR):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
        print("Removed earlier tables and figures.")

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
