"""Calendar table: weekday, month end, payday window and UK (England) bank holidays.

Assumptions (documented in docs/decisions.md):

* The ATMs are in the UK (the R documentation of the data says "England"), so England bank
  holidays from the ``holidays`` package are used. ``holidays`` covers 1996-1998; the test-suite
  compares its output with the real bank holiday dates of that period.
* Payday window = the last 3 calendar days of a month and the first 2 days of the next one.
  It is defined in advance from domain knowledge (salaries are usually paid at the end of the
  month), not tuned on the data.
"""

from __future__ import annotations

from collections.abc import Iterable

import holidays
import pandas as pd

HOLIDAY_SUBDIVISION = "ENG"
PAYDAY_LAST_DAYS = 3
PAYDAY_FIRST_DAYS = 2


def uk_bank_holidays(years: Iterable[int]) -> dict[pd.Timestamp, str]:
    """Return {date: name} of England bank holidays for the given years."""
    found = holidays.UnitedKingdom(subdiv=HOLIDAY_SUBDIVISION, years=sorted(set(years)))
    return {pd.Timestamp(day): name for day, name in found.items()}


def build_calendar(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DataFrame:
    """Build one row per day from ``start`` to ``end`` (inclusive) with calendar features.

    Columns: date, weekday (0 = Monday), weekday_name, is_weekend, day_of_month, month, year,
    days_in_month, is_month_end, days_to_month_end, is_payday_window, is_uk_bank_holiday,
    holiday_name, is_day_before_holiday, is_day_after_holiday.
    """
    dates = pd.date_range(start, end, freq="D")
    # one extra year on each side so the day-before / day-after flags work at the edges
    bank_holidays = uk_bank_holidays(range(dates[0].year - 1, dates[-1].year + 2))

    calendar = pd.DataFrame({"date": dates})
    calendar["weekday"] = dates.day_of_week
    calendar["weekday_name"] = dates.day_name()
    calendar["is_weekend"] = (calendar["weekday"] >= 5).astype(int)
    calendar["day_of_month"] = dates.day
    calendar["month"] = dates.month
    calendar["year"] = dates.year
    calendar["days_in_month"] = dates.days_in_month
    calendar["days_to_month_end"] = calendar["days_in_month"] - calendar["day_of_month"]
    calendar["is_month_end"] = (calendar["days_to_month_end"] == 0).astype(int)
    calendar["is_payday_window"] = (
        (calendar["days_to_month_end"] < PAYDAY_LAST_DAYS)
        | (calendar["day_of_month"] <= PAYDAY_FIRST_DAYS)
    ).astype(int)
    calendar["is_uk_bank_holiday"] = pd.Series(dates).isin(bank_holidays.keys()).astype(int).to_numpy()
    calendar["holiday_name"] = [bank_holidays.get(day) for day in dates]
    one_day = pd.Timedelta(days=1)
    calendar["is_day_before_holiday"] = [int((day + one_day) in bank_holidays) for day in dates]
    calendar["is_day_after_holiday"] = [int((day - one_day) in bank_holidays) for day in dates]
    return calendar
