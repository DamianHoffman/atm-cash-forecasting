-- Schema of the ATMOS SQLite database.
-- Dates are ISO text (yyyy-mm-dd); booleans are 0/1; a NULL value means "missing" (never filled in here).
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS data_quality_issues;
DROP TABLE IF EXISTS atm_daily;
DROP TABLE IF EXISTS calendar;
DROP TABLE IF EXISTS dataset_info;

CREATE TABLE dataset_info (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE calendar (
    date                  TEXT PRIMARY KEY,
    weekday               INTEGER NOT NULL CHECK (weekday BETWEEN 0 AND 6),  -- 0 = Monday
    weekday_name          TEXT    NOT NULL,
    is_weekend            INTEGER NOT NULL,
    day_of_month          INTEGER NOT NULL,
    month                 INTEGER NOT NULL,
    year                  INTEGER NOT NULL,
    days_in_month         INTEGER NOT NULL,
    days_to_month_end     INTEGER NOT NULL,
    is_month_end          INTEGER NOT NULL,
    is_payday_window      INTEGER NOT NULL,   -- last 3 days of a month + first 2 days of the next
    is_uk_bank_holiday    INTEGER NOT NULL,   -- England bank holidays from the `holidays` package
    holiday_name          TEXT,
    is_day_before_holiday INTEGER NOT NULL,
    is_day_after_holiday  INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE atm_daily (
    series_id TEXT NOT NULL,
    date      TEXT NOT NULL REFERENCES calendar (date),
    value     REAL CHECK (value IS NULL OR value >= 0),
    PRIMARY KEY (series_id, date)
) WITHOUT ROWID;

CREATE TABLE data_quality_issues (
    issue_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id  TEXT,              -- NULL when the issue affects many ATMs at once
    date_from  TEXT    NOT NULL,
    date_to    TEXT    NOT NULL,
    issue_type TEXT    NOT NULL,
    n_days     INTEGER NOT NULL,
    details    TEXT,
    decision   TEXT    NOT NULL   -- what we do about it
);
