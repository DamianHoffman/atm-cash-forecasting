-- Data-quality checks. Every finding becomes a row in data_quality_issues together with the decision taken.
-- Thresholds were fixed in advance (not tuned on the data): robust z >= 5, level ratio >= 1.75, zero streak >= 3 days,
-- system-wide missing day = at least 25% of the ATMs missing, system-wide low-demand day = at least half of the ATMs
-- below 50% of their usual same-weekday level.
DELETE FROM data_quality_issues;

-- 1. Days that are absent from atm_daily altogether (recursive CTE builds the full date grid).
WITH RECURSIVE bounds AS (
    SELECT MIN(date) AS d0, MAX(date) AS d1 FROM atm_daily
), grid(date) AS (
    SELECT d0 FROM bounds
    UNION ALL
    SELECT date(date, '+1 day') FROM grid, bounds WHERE date < d1
), atms AS (
    SELECT DISTINCT series_id FROM atm_daily
)
INSERT INTO data_quality_issues (series_id, date_from, date_to, issue_type, n_days, details, decision)
SELECT s.series_id, g.date, g.date, 'missing_calendar_day', 1,
       'no row for this ATM and day',
       'would be added with a NULL value (treated like any missing value)'
FROM atms AS s
CROSS JOIN grid AS g
LEFT JOIN atm_daily AS a ON a.series_id = s.series_id AND a.date = g.date
WHERE a.date IS NULL;

-- 2. Runs of consecutive missing values per ATM (gaps-and-islands with ROW_NUMBER).
WITH numbered AS (
    SELECT series_id, date, value,
           ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date) AS rn
    FROM atm_daily
), flagged AS (
    SELECT series_id, date,
           rn - ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date) AS grp
    FROM numbered WHERE value IS NULL
)
INSERT INTO data_quality_issues (series_id, date_from, date_to, issue_type, n_days, details, decision)
SELECT series_id, MIN(date), MAX(date), 'missing_value_run', COUNT(*),
       printf('%d consecutive missing day(s)', COUNT(*)),
       'kept as NULL in the database; models impute it with past data only; excluded from every accuracy metric'
FROM flagged
GROUP BY series_id, grp;

-- 3. Days on which many ATMs are missing at once: a data-feed problem, not an ATM problem.
WITH n AS (
    SELECT COUNT(DISTINCT series_id) AS n_atms FROM atm_daily
), per_date AS (
    SELECT date, SUM(value IS NULL) AS n_missing FROM atm_daily GROUP BY date
)
INSERT INTO data_quality_issues (series_id, date_from, date_to, issue_type, n_days, details, decision)
SELECT NULL, date, date, 'system_wide_missing_day', 1,
       printf('%d of %d ATMs missing', n_missing, n_atms),
       'treated like other missing values; reported separately because the likely cause is the data feed'
FROM per_date, n
WHERE n_missing * 4 >= n_atms;

-- 4. Runs of zero withdrawals. Short runs are normal for some ATMs; 3+ days could be an outage.
WITH numbered AS (
    SELECT series_id, date, value,
           ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date) AS rn
    FROM atm_daily
), flagged AS (
    SELECT series_id, date,
           rn - ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date) AS grp
    FROM numbered WHERE value = 0
)
INSERT INTO data_quality_issues (series_id, date_from, date_to, issue_type, n_days, details, decision)
SELECT series_id, MIN(date), MAX(date),
       CASE WHEN COUNT(*) >= 3 THEN 'zero_streak' ELSE 'zero_run_short' END,
       COUNT(*),
       printf('%d consecutive day(s) with zero withdrawals', COUNT(*)),
       CASE WHEN COUNT(*) >= 3
            THEN 'kept as observed (outage and zero demand cannot be told apart); monitor.py alerts on streaks of 3+ days'
            ELSE 'kept as observed: a zero is a valid value (most zeros fall on weekends); no correction' END
FROM flagged
GROUP BY series_id, grp;

-- 5. Outliers: robust z-score against the same ATM and weekday (whole series). Zeros are handled in check 4.
--    Caveat: after a level shift (check 6) the whole-series baseline is stale, so values on the new level
--    can be flagged as outliers too; the report lists such ATMs separately.
INSERT INTO data_quality_issues (series_id, date_from, date_to, issue_type, n_days, details, decision)
SELECT series_id, date, date,
       CASE WHEN robust_z > 0 THEN 'outlier_high' ELSE 'outlier_low' END, 1,
       printf('value %.2f, same-weekday median %.2f, robust z %.1f', value, median_value, robust_z),
       'kept (no winsorising): extreme days are real demand; error analysis checks how forecasts behave on them'
FROM v_robust_z
WHERE ABS(robust_z) >= 5 AND value > 0;

-- 6. Suspicious jumps = level shifts of the 28-day mean (consecutive flagged days become one issue).
WITH flagged AS (
    SELECT series_id, date, level_ratio,
           CAST(julianday(date) AS INTEGER) - ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date) AS grp
    FROM v_level_shift WHERE is_shift = 1
)
INSERT INTO data_quality_issues (series_id, date_from, date_to, issue_type, n_days, details, decision)
SELECT series_id, MIN(date), MAX(date), 'level_shift', COUNT(*),
       printf('28-day mean changed by a factor between %.2f and %.2f versus the previous 28 days', MIN(level_ratio), MAX(level_ratio)),
       'kept; features are scaled by the recent 28-day level, so models adapt to a new level'
FROM flagged
GROUP BY series_id, grp;

-- 7. System-wide low-demand days: at least half of the (at least 25% of all) ATMs report less than 50% of their usual
--    same-weekday demand. Bank-holiday context explains many of them; the others point to a problem outside the ATMs.
INSERT INTO data_quality_issues (series_id, date_from, date_to, issue_type, n_days, details, decision)
SELECT NULL, date, date, 'system_wide_low_demand_day', 1,
       printf('%d of %d ATMs below 50%% of their usual same-weekday level (average ratio %.2f); %s',
              n_low, n_atms_scored, mean_ratio,
              CASE WHEN is_uk_bank_holiday = 1 THEN 'bank holiday: ' || holiday_name
                   WHEN is_day_before_holiday = 1 THEN 'day before a bank holiday'
                   WHEN is_day_after_holiday = 1 THEN 'day after a bank holiday'
                   ELSE 'no bank holiday nearby' END),
       CASE WHEN is_uk_bank_holiday = 1 OR is_day_before_holiday = 1 OR is_day_after_holiday = 1
            THEN 'kept; explained by the bank-holiday calendar'
            ELSE 'kept; NOT explained by the calendar: ask the data owner (feed or network problem?); no model can forecast such a day' END
FROM v_network_low_days
WHERE n_atms_scored >= (SELECT COUNT(DISTINCT series_id) FROM atm_daily) / 4 AND share_low >= 0.5;
