"""Tests for atmcast.calendar_features, including the coverage of the holidays package."""

from __future__ import annotations

import pandas as pd

from atmcast.calendar_features import build_calendar, uk_bank_holidays

# England bank holidays between the first and the last day of the NN5 data (1996-03-18 .. 1998-05-17),
# written down independently of the `holidays` package (Easter: 7 Apr 1996, 30 Mar 1997, 12 Apr 1998).
EXPECTED_BANK_HOLIDAYS = {
    "1996-04-05": "Good Friday",
    "1996-04-08": "Easter Monday",
    "1996-05-06": "May Day",
    "1996-05-27": "Spring Bank Holiday",
    "1996-08-26": "Late Summer Bank Holiday",
    "1996-12-25": "Christmas Day",
    "1996-12-26": "Boxing Day",
    "1997-01-01": "New Year's Day",
    "1997-03-28": "Good Friday",
    "1997-03-31": "Easter Monday",
    "1997-05-05": "May Day",
    "1997-05-26": "Spring Bank Holiday",
    "1997-08-25": "Late Summer Bank Holiday",
    "1997-12-25": "Christmas Day",
    "1997-12-26": "Boxing Day",
    "1998-01-01": "New Year's Day",
    "1998-04-10": "Good Friday",
    "1998-04-13": "Easter Monday",
    "1998-05-04": "May Day",
}


def test_holidays_package_covers_1996_to_1998() -> None:
    found = uk_bank_holidays([1996, 1997, 1998])
    inside = {
        day.strftime("%Y-%m-%d"): name
        for day, name in found.items()
        if pd.Timestamp("1996-03-18") <= day <= pd.Timestamp("1998-05-17")
    }

    assert inside == EXPECTED_BANK_HOLIDAYS


def test_first_day_of_the_data_is_a_monday() -> None:
    calendar = build_calendar("1996-03-18", "1996-03-24")

    assert calendar["weekday"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert calendar["weekday_name"].iloc[0] == "Monday"
    assert calendar["is_weekend"].tolist() == [0, 0, 0, 0, 0, 1, 1]


def test_month_end_and_payday_window_flags() -> None:
    calendar = build_calendar("1996-02-26", "1996-03-04").set_index("date")  # 1996 is a leap year

    assert calendar.loc["1996-02-29", "is_month_end"] == 1
    assert calendar.loc["1996-02-28", "is_month_end"] == 0
    window = calendar["is_payday_window"]
    assert window.loc["1996-02-26"] == 0  # 4th day from the end
    assert window.loc["1996-02-27"] == 1  # last 3 days: 27, 28, 29
    assert window.loc["1996-03-02"] == 1  # first 2 days: 1, 2
    assert window.loc["1996-03-03"] == 0


def test_bank_holiday_flags_names_and_neighbours() -> None:
    calendar = build_calendar("1996-12-23", "1996-12-28").set_index("date")

    assert calendar.loc["1996-12-25", "holiday_name"] == "Christmas Day"
    assert calendar.loc["1996-12-24", "is_day_before_holiday"] == 1
    assert calendar.loc["1996-12-24", "is_uk_bank_holiday"] == 0
    assert calendar.loc["1996-12-26", "is_day_after_holiday"] == 1  # Boxing Day follows Christmas Day
    assert calendar.loc["1996-12-26", "is_uk_bank_holiday"] == 1
    assert calendar.loc["1996-12-23", "holiday_name"] is None or pd.isna(calendar.loc["1996-12-23", "holiday_name"])


def test_neighbour_flags_work_across_a_year_boundary() -> None:
    calendar = build_calendar("1997-12-31", "1997-12-31").set_index("date")  # next day is New Year's Day 1998

    assert calendar.loc["1997-12-31", "is_day_before_holiday"] == 1
