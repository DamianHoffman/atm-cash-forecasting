"""SQLite database: loads the data, builds the calendar, runs the SQL data-quality checks.

The SQL itself lives in the ``sql/`` folder (schema, views, quality checks). Python only
loads the rows and executes those scripts, so the logic stays readable and testable in SQL.

Run from the repository root:

    python -m atmcast.db build
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from atmcast import loader
from atmcast.calendar_features import build_calendar

DEFAULT_DB_PATH = Path("db/atmos.sqlite")
DEFAULT_SQL_DIR = Path("sql")
CALENDAR_PADDING_DAYS = 14  # future days with calendar features, so forecasts beyond the data are possible


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the database with foreign keys switched on."""
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def build_database(
    db_path: Path,
    long_data: pd.DataFrame,
    metadata: dict[str, str] | None = None,
    sql_dir: Path = DEFAULT_SQL_DIR,
) -> None:
    """(Re)create the database: schema, calendar, observations, views, then quality checks."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    last_day = long_data["date"].max() + pd.Timedelta(days=CALENDAR_PADDING_DAYS)
    calendar = build_calendar(long_data["date"].min(), last_day)
    calendar["date"] = calendar["date"].dt.strftime("%Y-%m-%d")
    calendar = calendar.astype(object).where(calendar.notna(), None)  # NaN -> NULL

    observations = [
        (series_id, day, None if pd.isna(value) else float(value))
        for series_id, day, value in zip(
            long_data["series_id"],
            long_data["date"].dt.strftime("%Y-%m-%d"),
            long_data["value"],
            strict=True,
        )
    ]
    info = {"n_series": str(long_data["series_id"].nunique()), **(metadata or {})}

    def run_script(connection: sqlite3.Connection, name: str) -> None:
        connection.executescript((sql_dir / name).read_text(encoding="utf-8"))

    with closing(connect(db_path)) as connection:
        run_script(connection, "schema.sql")
        connection.executemany(
            f"INSERT INTO calendar VALUES ({','.join('?' * len(calendar.columns))})",
            calendar.itertuples(index=False, name=None),
        )
        connection.executemany("INSERT INTO atm_daily VALUES (?, ?, ?)", observations)
        connection.executemany("INSERT INTO dataset_info VALUES (?, ?)", sorted(info.items()))
        run_script(connection, "views.sql")
        run_script(connection, "quality_checks.sql")
        connection.commit()


def query(db_path: Path, sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a SELECT and return the result as a DataFrame."""
    with closing(connect(db_path)) as connection:
        return pd.read_sql_query(sql, connection, params=params)


def _series_order(name: str) -> tuple[int, str]:
    match = re.fullmatch(r"T(\d+)", name)
    return (int(match.group(1)), name) if match else (10**9, name)


def read_wide(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return one row per day and one column per ATM (T1, T2, ...). NaN marks a missing value."""
    long = query(db_path, "SELECT series_id, date, value FROM atm_daily")
    long["date"] = pd.to_datetime(long["date"])
    wide = long.pivot(index="date", columns="series_id", values="value").sort_index()
    return wide[sorted(wide.columns, key=_series_order)]


def read_calendar(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return the calendar table with ``date`` as datetime."""
    calendar = query(db_path, "SELECT * FROM calendar ORDER BY date")
    calendar["date"] = pd.to_datetime(calendar["date"])
    return calendar


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.db", description="Build the SQLite database.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="load the raw data into SQLite and run the quality checks")
    build.add_argument("--raw-dir", type=Path, default=loader.DEFAULT_RAW_DIR)
    build.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args(argv)

    dataset = loader.load_nn5(args.raw_dir)
    build_database(args.db, dataset.data, dataset.metadata)
    issues = query(
        args.db,
        "SELECT issue_type, COUNT(*) AS issues, SUM(n_days) AS days FROM data_quality_issues "
        "GROUP BY issue_type ORDER BY issue_type",
    )
    print(f"Database written to {args.db} (source: {dataset.metadata['source']})")
    print(issues.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
