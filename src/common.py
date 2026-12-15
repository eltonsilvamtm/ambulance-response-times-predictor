"""Shared by Student B's steps: database connection, printed report, table output,
and the constants that both the cleaning and the feature step use."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, inspect, text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# Facts about the data that more than one step needs.
# The eight timestamp columns of `incidents`, in stage order
# (TOC, ORD, MOB, IA, LS, AH, MAV, CD).
STAMP_COLS = ["received_at", "dispatched_at", "mobile_at", "arrived_at", "left_scene_at",
              "at_hospital_at", "available_at", "closed_at"]
# Priority code -> (name, rank). A higher rank is more urgent (from the
# dataset description).
PRIORITY = {"E": ("Echo", 6), "D": ("Delta", 5), "C": ("Charlie", 4), "B": ("Bravo", 3),
            "A": ("Alpha", 2), "O": ("Omega", 1)}
PRIORITY_RANK = {code: rank for code, (_, rank) in PRIORITY.items()}


LINE = "=" * 65
GENERATED_FILES: list[str] = []     # evidence files written by save_table, listed by finish()


def banner(title: str) -> None:
    """Print a title between two lines of '=' (the layout Student A's steps use).

    Args:
        title: text to print, in capitals.

    Returns:
        None.
    """
    print(LINE)
    print(title)
    print(LINE, flush=True)


def section(number: int, title: str) -> None:
    """Print a numbered section heading, for example '2. REFERENCE TABLES'.

    Args:
        number: section number.
        title: section name; printed in capitals.

    Returns:
        None.
    """
    print(f"\n{number}. {title.upper()}", flush=True)


def log(msg: str) -> None:
    """Print one line of the step's report.

    Args:
        msg: text to print.

    Returns:
        None.
    """
    print(msg, flush=True)


def check_passed(label: str) -> None:
    """Print a check that passed, as 'PASS | label'.

    The check itself is an assert just before the call, which stops the step
    if it fails, so only passed checks reach this line.

    Args:
        label: what was checked.

    Returns:
        None.
    """
    print(f"PASS | {label}", flush=True)


def finish(title: str) -> None:
    """Print the evidence files written by this step, then the closing banner.

    Args:
        title: closing message, for example 'DATA CLEANING COMPLETED SUCCESSFULLY'.

    Returns:
        None.
    """
    if GENERATED_FILES:
        print("\nGenerated files:")
        for name in GENERATED_FILES:
            print(name)
        print(f"\nFiles saved to: {config.TAB_DIR}")
    print("\n" + LINE)
    print(title)
    print(LINE, flush=True)


def get_engine():
    """Open the connection to the project database.

    Args:
        None. The address comes from config.DB_URL.

    Returns:
        A SQLAlchemy engine.
    """
    return create_engine(config.DB_URL)


def run_sql_script(engine, path: Path) -> None:
    """Run a .sql file one statement at a time.

    Comment lines are skipped. Works on SQLite and PostgreSQL.

    Args:
        engine: SQLAlchemy engine.
        path: path of the .sql file.

    Returns:
        None.
    """
    script = "\n".join(line for line in path.read_text().splitlines()
                       if not line.strip().startswith("--"))
    with engine.begin() as con:
        for statement in script.split(";"):
            if statement.strip():
                con.execute(text(statement))


def drop_tables(engine, names: list[str]) -> None:
    """Remove tables so a step can rebuild them from scratch.

    Args:
        engine: SQLAlchemy engine.
        names: list of table names; a table that does not exist is ignored.

    Returns:
        None.
    """
    with engine.begin() as con:
        for table_name in names:
            con.execute(text(f"DROP TABLE IF EXISTS {table_name}"))


def create_schema(engine) -> None:
    """Create Student B's tables if they do not exist.

    Runs sql/schema_input.sql, which defines stations, incidents (with its
    indexes) and incident_features. The other cleaned tables are created when
    they are first written. The raw tables come from Student A's ingest step and
    are never created or changed here.

    Args:
        engine: SQLAlchemy engine.

    Returns:
        None.
    """
    run_sql_script(engine, config.SQL_DIR / "schema_input.sql")


def write_table(engine, df: pd.DataFrame, name: str, chunksize: int = 50_000) -> None:
    """Append rows to a table that schema.sql has already created.

    Args:
        engine: SQLAlchemy engine.
        df: rows to write; column names must match the table.
        name: table name.
        chunksize: rows per batch.

    Returns:
        None. Prints the number of rows written.
    """
    df.to_sql(name, engine, if_exists="append", index=False, chunksize=chunksize)
    log(f"Table {name}: {len(df)} rows written")


def read_sql(query: str, engine=None, parse_dates=None) -> pd.DataFrame:
    """Run a query and return the result as a DataFrame.

    Args:
        query: SQL text.
        engine: SQLAlchemy engine; a new one is opened if omitted.
        parse_dates: columns to convert to timestamps.

    Returns:
        DataFrame with the query result.
    """
    engine = engine or get_engine()
    with engine.connect() as con:
        return pd.read_sql(text(query), con, parse_dates=parse_dates)


def save_table(df: pd.DataFrame, filename: str, index: bool = False) -> Path:
    """Write an evidence table to outputs/tables as CSV.

    Args:
        df: table to save.
        filename: file name inside outputs/tables.
        index: whether to write the DataFrame index.

    Returns:
        Path of the file written. The file name is listed by finish().
    """
    path = config.TAB_DIR / filename
    df.to_csv(path, index=index)
    GENERATED_FILES.append(filename)
    return path


def table_rows(engine, name: str) -> int | None:
    """Count the rows of a table.

    Args:
        engine: SQLAlchemy engine.
        name: table name.

    Returns:
        The row count (int), or None if the table does not exist.
    """
    if name not in inspect(engine).get_table_names():
        return None
    with engine.connect() as con:
        return int(con.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar())


def require_tables(engine, names: list[str], how_to_fix: str) -> None:
    """Stop with a clear message if a table this step reads is missing or empty.

    Prints 'PASS | table: rows' for each table that is present, and
    'FAIL | table: missing' (or 'empty') for each that is not, then stops
    before anything in the database is changed.

    Args:
        engine: SQLAlchemy engine.
        names: tables the step reads.
        how_to_fix: what the user should run first; printed when a table is missing.

    Returns:
        None. Raises SystemExit if any table is missing or empty.
    """
    problems = []
    for name in names:
        rows = table_rows(engine, name)
        if rows is None:
            problems.append(f"{name}: missing")
        elif rows == 0:
            problems.append(f"{name}: empty")
        else:
            print(f"PASS | {name}: {rows}", flush=True)
    if problems:
        for problem in problems:
            print(f"FAIL | {problem}", flush=True)
        print(f"\nDatabase: {config.DB_URL}")
        print(how_to_fix, flush=True)
        raise SystemExit("INPUT CHECK FAILED")
