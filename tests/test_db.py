"""Tests for atmcast.db: schema, SQL data-quality checks and views on a small synthetic dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atmcast import db

WEEKLY_SHAPE = np.array([1.0, 1.1, 1.3, 1.6, 1.4, 0.7, 0.9])  # Monday ... Sunday


def synthetic_long() -> pd.DataFrame:
    """Six ATMs, 120 days from a Monday. T1 and T2 carry deliberate problems of every kind.

    Six ATMs so that a problem in one ATM (17%) stays below the 25% "system-wide" threshold,
    while day 60 (three ATMs missing at once = 50%) is a system-wide missing day.
    """
    dates = pd.date_range("1997-01-06", periods=120, freq="D")
    base = 10 * WEEKLY_SHAPE[dates.day_of_week] * (1 + 0.02 * np.sin(np.arange(120)))
    series = {f"T{k}": base * (1 + 0.1 * k) for k in range(1, 7)}
    t1, t2, t3 = series["T1"], series["T2"], series["T3"]
    t1[10:13] = np.nan  # run of 3 missing days
    t1[20:23] = 0.0  # zero streak of 3 days
    t1[30] = 0.0  # single zero day
    t1[52] = 6 * t1[52]  # high outlier on a Thursday
    t2[80:] = 2.2 * t2[80:]  # level shift (in another ATM: a shift also inflates the whole-series robust z)
    for values in (t1, t2, t3):
        values[60] = np.nan  # system-wide missing day: 3 of 6 ATMs
    for values in series.values():
        values[100] = 0.2 * values[100]  # every ATM drops to 20% on the same day, no holiday nearby (1997-04-16)
    long = pd.concat(
        [pd.DataFrame({"series_id": name, "date": dates, "value": values}) for name, values in series.items()]
    )
    return long[~((long["series_id"] == "T2") & (long["date"] == dates[50]))].reset_index(drop=True)  # absent row


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("db") / "test.sqlite"
    db.build_database(path, synthetic_long(), {"source": "synthetic"})
    return path


def _issues(database: Path) -> pd.DataFrame:
    return db.query(database, "SELECT * FROM data_quality_issues")


def test_every_injected_problem_is_found_by_sql(database: Path) -> None:
    issues = _issues(database)

    def found(issue_type: str, series_id: str | None) -> pd.DataFrame:
        rows = issues[issues["issue_type"] == issue_type]
        return rows[rows["series_id"].isna()] if series_id is None else rows[rows["series_id"] == series_id]

    assert found("missing_calendar_day", "T2")["date_from"].tolist() == ["1997-02-25"]
    assert 3 in found("missing_value_run", "T1")["n_days"].tolist()
    assert found("system_wide_missing_day", None)["date_from"].tolist() == ["1997-03-07"]
    assert found("zero_streak", "T1")["n_days"].tolist() == [3]
    assert found("zero_run_short", "T1")["n_days"].tolist() == [1]
    assert found("outlier_high", "T1")["date_from"].tolist() == ["1997-02-27"]
    assert not found("level_shift", "T2").empty
    assert found("level_shift", "T1").empty  # T1 has the outlier but no shift
    low_day = found("system_wide_low_demand_day", None)
    assert low_day["date_from"].tolist() == ["1997-04-16"]
    assert "NOT explained" in low_day["decision"].iloc[0]  # no bank holiday nearby, so the calendar cannot explain it
    assert issues["decision"].str.len().min() > 10  # every issue carries a decision


def test_calendar_is_joined_and_padded(database: Path) -> None:
    calendar = db.read_calendar(database)

    assert calendar["date"].iloc[0] == pd.Timestamp("1997-01-06")
    assert calendar["date"].iloc[-1] == pd.Timestamp("1997-05-05") + pd.Timedelta(days=db.CALENDAR_PADDING_DAYS)
    assert db.query(database, "SELECT COUNT(*) AS n FROM v_atm_enriched").loc[0, "n"] == 719  # 6 x 120 - 1 absent row


def test_read_wide_has_one_column_per_atm_and_nan_for_missing(database: Path) -> None:
    wide = db.read_wide(database)

    assert list(wide.columns) == [f"T{k}" for k in range(1, 7)]
    assert wide.shape == (120, 6)
    assert wide["T1"].isna().sum() == 4  # 3-day run + the system-wide day
    assert wide["T2"].isna().sum() == 2  # absent row (-> NaN after pivot) + the system-wide day


def test_zscore_view_flags_the_spike_using_only_the_past(database: Path) -> None:
    flags = db.query(database, "SELECT * FROM v_zscore_flags WHERE is_anomaly = 1 AND series_id = 'T1'")

    assert "1997-02-27" in flags["date"].tolist()
    spike = flags[flags["date"] == "1997-02-27"].iloc[0]
    assert spike["z_score"] > 10


def test_weekday_profile_and_summary_views(database: Path) -> None:
    profile = db.query(database, "SELECT * FROM v_weekday_profile WHERE series_id = 'T2'")
    summary = db.query(database, "SELECT * FROM v_atm_summary WHERE series_id = 'T2'").iloc[0]

    assert profile["weekday"].tolist() == list(range(7))
    assert profile.loc[profile["weekday"] == 3, "relative_level"].iloc[0] > 1.3  # Thursday is the peak
    assert summary["n_days"] == 119 and summary["n_missing"] == 1
    assert summary["std_value"] > 0


def test_rebuilding_replaces_the_database(tmp_path: Path) -> None:
    path = tmp_path / "again.sqlite"
    db.build_database(path, synthetic_long())
    db.build_database(path, synthetic_long())

    assert db.query(path, "SELECT COUNT(*) AS n FROM atm_daily").loc[0, "n"] == 719
