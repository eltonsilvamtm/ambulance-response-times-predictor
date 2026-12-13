"""Replace data/input/features_tables.sqlite with the three tables from a new Student B database.

    python tools/refresh_input.py "/path/to/student B/data/dfb.sqlite"

Opens Student B's database read-only, copies incidents, incident_features and stations into a
temporary file using the layout in sql/schema_input.sql, checks the row counts, and only then
replaces the input file. Afterwards copy it to data/dfb.sqlite and run: python run.py --student-c
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

TABLES = ["stations", "incidents", "incident_features"]


def main(source, target=None):
    source = Path(source)
    target = Path(target) if target else config.INPUT_DB
    if not source.exists():
        sys.exit(f"not found: {source}")
    tmp = target.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    tmp.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(f"file:{tmp.as_posix()}", uri=True)
    con.executescript((config.SQL_DIR / "schema_input.sql").read_text())
    con.execute("ATTACH DATABASE ? AS src", (f"file:{source.as_posix()}?mode=ro",))
    for t in TABLES:
        src_cols = {r[1] for r in con.execute(f"PRAGMA src.table_info({t})")}
        dst_cols = [r[1] for r in con.execute(f"PRAGMA main.table_info({t})")]
        missing = [c for c in dst_cols if c not in src_cols]
        if missing:
            sys.exit(f"{t}: source lacks columns {missing}; update sql/schema_input.sql first")
        cols = ", ".join(dst_cols)
        con.execute(f"INSERT INTO main.{t} ({cols}) SELECT {cols} FROM src.{t}")
    con.commit()
    for t in TABLES:
        a = con.execute(f"SELECT COUNT(*) FROM src.{t}").fetchone()[0]
        b = con.execute(f"SELECT COUNT(*) FROM main.{t}").fetchone()[0]
        print(f"  {t:<18} source {a:>9,}  copied {b:>9,}")
        if a != b or b == 0:
            con.close()
            tmp.unlink()
            sys.exit(f"row count mismatch in {t}; input not replaced")
    con.execute("DETACH DATABASE src")
    con.close()
    tmp.replace(target)
    print(f"replaced {target}; now copy it to data/dfb.sqlite and run: python run.py --student-c")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])   # optional second argument: write somewhere other than the input file
