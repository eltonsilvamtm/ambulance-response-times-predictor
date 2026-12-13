"""Step 0: check that Student B's hand-over database is usable before any model is trained.

Stops with a clear message if a table is missing or empty, a column the model step reads is
missing, or the number of feature rows differs from the number of ambulance calls.
"""
import sqlite3
import sys

from model_common import FEATURE_GROUPS, CATEGORICAL, config

REQUIRED_INCIDENT_COLUMNS = ["incident_id", "service", "year", "priority", "station_id",
                             "received_at", "wait_min", "flag_wait_over_cap", "wait_usable"]


def fail(msg):
    print(f"INPUT CHECK FAILED: {msg}")
    sys.exit(1)


def main(db_path=config.DB_PATH):
    if not db_path.exists():
        fail(f"{db_path} not found. Put Student B's file at {config.INPUT_DB}, copy it to data/dfb.sqlite and run python run.py --student-c")
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)

    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    counts = {}
    for t in ["incidents", "incident_features", "stations"]:
        if t not in tables:
            fail(f"table '{t}' is missing")
        counts[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        if counts[t] == 0:
            fail(f"table '{t}' is empty")

    def columns(t):
        return {r[1] for r in con.execute(f"PRAGMA table_info({t})")}

    missing = [c for c in REQUIRED_INCIDENT_COLUMNS if c not in columns("incidents")]
    if missing:
        fail(f"incidents is missing columns {missing}")
    needed = [c for cols in FEATURE_GROUPS.values() for c in cols if c not in CATEGORICAL]
    missing = [c for c in needed if c not in columns("incident_features")]
    if missing:
        fail(f"incident_features is missing columns {missing} (update FEATURE_GROUPS in src/model_common.py?)")

    n_amb = con.execute("SELECT COUNT(*) FROM incidents WHERE service='ambulance'").fetchone()[0]
    if counts["incident_features"] != n_amb:
        fail(f"{counts['incident_features']} feature rows but {n_amb} ambulance calls")
    orphan = con.execute("""SELECT COUNT(*) FROM incident_features f
                            LEFT JOIN incidents i USING (incident_id)
                            WHERE i.incident_id IS NULL OR i.service <> 'ambulance'""").fetchone()[0]
    if orphan:
        fail(f"{orphan} feature rows do not belong to an ambulance call")

    usable = con.execute("SELECT COUNT(*) FROM incidents WHERE service='ambulance' AND wait_usable=1").fetchone()[0]
    print("input check passed")
    for t, n in counts.items():
        print(f"  {t:<18} {n:>9,}")
    print(f"  ambulance calls    {n_amb:>9,}")
    print(f"  usable for target  {usable:>9,}")


if __name__ == "__main__":
    main()
