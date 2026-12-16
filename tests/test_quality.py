"""Tests for atmcast.quality: calendar-alignment evidence and the report generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import db, quality
from atmcast.calendar_features import build_calendar
from tests.test_db import synthetic_long


def _wide_december(christmas_dip_day: str) -> pd.DataFrame:
    """Two ATMs, all of December 1996; demand dips on `christmas_dip_day`."""
    dates = pd.date_range("1996-12-01", "1996-12-31", freq="D")
    values = np.full((len(dates), 2), 10.0)
    values[list(dates.strftime("%Y-%m-%d")).index(christmas_dip_day)] = 2.0
    return pd.DataFrame(values, index=pd.Index(dates, name="date"), columns=["T1", "T2"])


def test_alignment_evidence_accepts_a_christmas_dip_on_25_december() -> None:
    calendar = build_calendar("1996-12-01", "1996-12-31")

    evidence = quality.calendar_alignment_evidence(_wide_december("1996-12-25"), calendar)

    assert evidence["christmas_day_is_lowest_in_every_year"] is True
    assert evidence["christmas"][0]["lowest_day"] == "1996-12-25"


def test_alignment_evidence_rejects_a_calendar_shifted_by_one_day() -> None:
    calendar = build_calendar("1996-12-01", "1996-12-31")

    evidence = quality.calendar_alignment_evidence(_wide_december("1996-12-26"), calendar)  # dip one day late

    assert evidence["christmas_day_is_lowest_in_every_year"] is False


def test_report_contains_every_section_and_computed_numbers(tmp_path: Path) -> None:
    path = tmp_path / "test.sqlite"
    db.build_database(path, synthetic_long(), {"source": "synthetic"})

    report = quality.build_report(path)

    for heading in ("## 1. Dataset", "## 3. Missing values", "## 4. Zeros", "## 5. Outliers", "## 6. Suspicious jumps", "## 7. System-wide low-demand days", "## 9. Evidence"):
        assert heading in report
    assert "6 ATMs, 120 days each" in report  # numbers come from SQL, not from text
    assert "1997-03-07" in report  # the injected system-wide missing day
    out = quality.write_report(path, tmp_path / "report.md")
    assert out.read_text(encoding="utf-8") == report
