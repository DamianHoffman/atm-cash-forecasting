-- Reporting views and window-function views. All of them are read-only.
DROP VIEW IF EXISTS v_atm_enriched;
DROP VIEW IF EXISTS v_atm_summary;
DROP VIEW IF EXISTS v_weekday_profile;
DROP VIEW IF EXISTS v_monthly_totals;
DROP VIEW IF EXISTS v_holiday_effect;
DROP VIEW IF EXISTS v_rolling;
DROP VIEW IF EXISTS v_zscore_flags;
DROP VIEW IF EXISTS v_robust_z;
DROP VIEW IF EXISTS v_level_shift;
DROP VIEW IF EXISTS v_network_low_days;

-- Join of the observations with the calendar.
CREATE VIEW v_atm_enriched AS
SELECT a.series_id, a.date, a.value,
       c.weekday, c.weekday_name, c.is_weekend, c.day_of_month, c.month, c.year,
       c.is_month_end, c.is_payday_window, c.is_uk_bank_holiday, c.holiday_name,
       c.is_day_before_holiday, c.is_day_after_holiday
FROM atm_daily AS a
JOIN calendar AS c ON c.date = a.date;

-- One row per ATM (GROUP BY). std is the population standard deviation, E[x^2] - E[x]^2.
CREATE VIEW v_atm_summary AS
SELECT series_id,
       COUNT(*)                AS n_days,
       SUM(value IS NULL)      AS n_missing,
       SUM(value = 0)          AS n_zero,
       AVG(value)              AS mean_value,
       MIN(value)              AS min_value,
       MAX(value)              AS max_value,
       SQRT(MAX(AVG(value * value) - AVG(value) * AVG(value), 0)) AS std_value
FROM atm_daily
GROUP BY series_id;

-- Demand by ATM and weekday, relative to the ATM's own mean (1.0 = average day).
CREATE VIEW v_weekday_profile AS
WITH atm_mean AS (
    SELECT series_id, AVG(value) AS atm_mean FROM atm_daily GROUP BY series_id
)
SELECT e.series_id, e.weekday, e.weekday_name,
       COUNT(e.value)                 AS n_obs,
       AVG(e.value)                   AS mean_value,
       AVG(e.value) / m.atm_mean      AS relative_level
FROM v_atm_enriched AS e
JOIN atm_mean AS m ON m.series_id = e.series_id
GROUP BY e.series_id, e.weekday;

-- Total withdrawals by calendar month.
CREATE VIEW v_monthly_totals AS
SELECT year, month,
       COUNT(DISTINCT series_id) AS n_atms,
       SUM(value)                AS total_withdrawals,
       AVG(value)                AS mean_per_atm_day,
       SUM(value IS NULL)        AS n_missing
FROM v_atm_enriched
GROUP BY year, month;

-- Demand on bank holidays and the days around them, relative to each ATM's mean.
CREATE VIEW v_holiday_effect AS
WITH atm_mean AS (
    SELECT series_id, AVG(value) AS atm_mean FROM atm_daily GROUP BY series_id
)
SELECT CASE WHEN e.is_uk_bank_holiday = 1       THEN 'bank holiday'
            WHEN e.is_day_before_holiday = 1    THEN 'day before holiday'
            WHEN e.is_day_after_holiday = 1     THEN 'day after holiday'
            ELSE 'other day' END                AS day_type,
       COUNT(e.value)                           AS n_obs,
       AVG(e.value / m.atm_mean)                AS mean_relative_level
FROM v_atm_enriched AS e
JOIN atm_mean AS m ON m.series_id = e.series_id
GROUP BY day_type;

-- Rolling averages (window functions). AVG ignores NULL, so missing days do not break the average.
CREATE VIEW v_rolling AS
SELECT series_id, date, value,
       AVG(value) OVER w7  AS mean_7d,
       AVG(value) OVER w28 AS mean_28d
FROM atm_daily
WINDOW w7  AS (PARTITION BY series_id ORDER BY date ROWS BETWEEN 6  PRECEDING AND CURRENT ROW),
       w28 AS (PARTITION BY series_id ORDER BY date ROWS BETWEEN 27 PRECEDING AND CURRENT ROW);

-- Seasonally aware z-score: today's value against the previous 8 same-weekday values of the same ATM.
-- Only the past is used, so the flag can run in production. The std has a floor of 15% of the mean
-- (so near-constant history does not produce huge z-scores); needs at least 5 past observations.
CREATE VIEW v_zscore_flags AS
WITH base AS (
    SELECT series_id, date, weekday, value,
           AVG(value)         OVER wd AS mean_8w,
           AVG(value * value) OVER wd AS mean_sq_8w,
           COUNT(value)       OVER wd AS n_8w
    FROM v_atm_enriched
    WINDOW wd AS (PARTITION BY series_id, weekday ORDER BY date ROWS BETWEEN 8 PRECEDING AND 1 PRECEDING)
), scored AS (
    SELECT *, SQRT(MAX(mean_sq_8w - mean_8w * mean_8w, 0)) AS std_8w FROM base
)
SELECT series_id, date, weekday, value, mean_8w, std_8w, n_8w,
       (value - mean_8w) / MAX(std_8w, 0.15 * mean_8w) AS z_score,
       CASE WHEN n_8w >= 5 AND ABS((value - mean_8w) / MAX(std_8w, 0.15 * mean_8w)) >= 4
            THEN 1 ELSE 0 END AS is_anomaly
FROM scored;

-- Robust z-score of each value against the median and MAD of the same ATM and weekday (whole series).
-- SQLite has no MEDIAN, so the median is the average of the middle row(s) of a ranked window.
-- This uses the whole series, so it is a data-quality tool, never a feature.
CREATE VIEW v_robust_z AS
WITH ranked AS (
    SELECT series_id, weekday, value,
           ROW_NUMBER() OVER (PARTITION BY series_id, weekday ORDER BY value) AS rn,
           COUNT(value)  OVER (PARTITION BY series_id, weekday)               AS cnt
    FROM v_atm_enriched WHERE value IS NOT NULL
), med AS (
    SELECT series_id, weekday, AVG(value) AS median_value
    FROM ranked WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2)
    GROUP BY series_id, weekday
), dev AS (
    SELECT e.series_id, e.weekday, e.date, e.value, m.median_value,
           ABS(e.value - m.median_value) AS abs_dev
    FROM v_atm_enriched AS e
    JOIN med AS m ON m.series_id = e.series_id AND m.weekday = e.weekday
    WHERE e.value IS NOT NULL
), dev_ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY series_id, weekday ORDER BY abs_dev) AS rn,
              COUNT(*)     OVER (PARTITION BY series_id, weekday)                  AS cnt
    FROM dev
), mad AS (
    SELECT series_id, weekday, AVG(abs_dev) AS mad_value
    FROM dev_ranked WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2)
    GROUP BY series_id, weekday
)
SELECT d.series_id, d.date, d.weekday, d.value, d.median_value, m.mad_value,
       0.6745 * (d.value - d.median_value) / MAX(m.mad_value, 0.1 * d.median_value, 1e-9) AS robust_z
FROM dev AS d
JOIN mad AS m ON m.series_id = d.series_id AND m.weekday = d.weekday;

-- Level shifts: the trailing 28-day mean compared with the 28-day mean one window earlier.
CREATE VIEW v_level_shift AS
WITH m AS (
    SELECT series_id, date,
           AVG(value) OVER w28                                              AS mean_28d,
           ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date)         AS rn
    FROM atm_daily
    WINDOW w28 AS (PARTITION BY series_id ORDER BY date ROWS BETWEEN 27 PRECEDING AND CURRENT ROW)
), lagged AS (
    SELECT series_id, date, rn, mean_28d,
           LAG(mean_28d, 28) OVER (PARTITION BY series_id ORDER BY date) AS prev_mean_28d
    FROM m
)
SELECT series_id, date, mean_28d, prev_mean_28d,
       mean_28d / prev_mean_28d AS level_ratio,
       CASE WHEN rn > 56 AND (mean_28d / prev_mean_28d >= 1.75 OR mean_28d / prev_mean_28d <= 1.0 / 1.75)
            THEN 1 ELSE 0 END   AS is_shift
FROM lagged
WHERE prev_mean_28d IS NOT NULL AND prev_mean_28d > 0;

-- Network-level view: on each day, how many ATMs sit far below their own usual level for that weekday?
-- (ratio to the mean of the previous 8 same-weekday values, past only). A day on which most ATMs drop at
-- once points to a cause outside the individual ATMs: the calendar (bank holiday) or a data/network problem.
CREATE VIEW v_network_low_days AS
WITH per_atm AS (
    SELECT date, series_id, value / mean_8w AS ratio
    FROM v_zscore_flags
    WHERE value IS NOT NULL AND n_8w >= 5 AND mean_8w > 0
)
SELECT p.date,
       COUNT(*)                            AS n_atms_scored,
       SUM(p.ratio < 0.5)                  AS n_low,
       1.0 * SUM(p.ratio < 0.5) / COUNT(*) AS share_low,
       AVG(p.ratio)                        AS mean_ratio,
       c.weekday_name, c.holiday_name, c.is_uk_bank_holiday, c.is_day_before_holiday, c.is_day_after_holiday
FROM per_atm AS p
JOIN calendar AS c ON c.date = p.date
GROUP BY p.date;
