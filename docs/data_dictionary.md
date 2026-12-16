# Data dictionary

## Database `db/atmos.sqlite` (built by `python -m atmcast.db build`)

Dates are ISO text (`yyyy-mm-dd`), booleans are 0/1, a NULL `value` means a missing observation.

### Table `atm_daily` (one row per ATM and day)

| column | meaning |
|---|---|
| series_id | ATM name, `T1` ... `T111` (the Monash naming; in the TSPred copy column `NN5.001` = `T1`) |
| date | calendar day |
| value | cash withdrawn that day, in the data's own units; NULL = missing; 0 = no withdrawals |

### Table `calendar` (one row per day, data range + 14 days)

| column | meaning |
|---|---|
| date | calendar day (primary key) |
| weekday | 0 = Monday ... 6 = Sunday |
| weekday_name | Monday ... Sunday |
| is_weekend | Saturday or Sunday |
| day_of_month, month, year, days_in_month | calendar parts |
| days_to_month_end | days until the last day of the month (0 = last day) |
| is_month_end | last calendar day of the month |
| is_payday_window | last 3 days of a month or first 2 days of a month |
| is_uk_bank_holiday | England bank holiday (`holidays` package) |
| holiday_name | name of the holiday, NULL otherwise |
| is_day_before_holiday, is_day_after_holiday | neighbours of a bank holiday |

### Table `data_quality_issues`

| column | meaning |
|---|---|
| issue_id | running number |
| series_id | ATM, NULL when the issue concerns many ATMs |
| date_from, date_to | first and last day of the issue |
| issue_type | `missing_calendar_day`, `missing_value_run`, `system_wide_missing_day`, `zero_run_short`, `zero_streak`, `outlier_high`, `outlier_low`, `level_shift`, `system_wide_low_demand_day` |
| n_days | length of the issue in days |
| details | numbers behind the finding |
| decision | what is done about it |

### Table `dataset_info` (`key`, `value`): provenance (`source`, `n_series`, `tspred_commit`, ...).

### Views

`v_atm_enriched` (observations joined with the calendar), `v_atm_summary` (per-ATM counts, mean, std), `v_weekday_profile` (relative demand by ATM and weekday), `v_monthly_totals`, `v_holiday_effect`, `v_rolling` (7- and 28-day means), `v_zscore_flags` (z-score against the previous 8 same weekdays, past only), `v_robust_z` (median/MAD z-score, whole series, diagnostic only), `v_level_shift` (28-day mean vs 28 days earlier), `v_network_low_days` (days on which most ATMs are far below their usual level).

## Model features (`features.FEATURE_NAMES`)

Origin *t* = last known day, horizon *h*, target day = *t + h*. `scale` = trailing 28-day mean of the ATM at *t*. Every value from the series is divided by `scale`.

| feature | meaning |
|---|---|
| log_scale | log(1 + scale): the size of the ATM |
| lag0 ... lag6 | value *k* days before the origin (lag0 = the origin day) |
| same_weekday_1 ... same_weekday_4 | the last four known values of the same weekday as the target day (1 = most recent) |
| same_weekday_mean4 | mean of those four values |
| mean7, mean14 | trailing means |
| std7, std28 | trailing standard deviations |
| zero_frac28 | share of zero days among the observed days of the last 28 days |
| missing_frac28 | share of missing days in the last 28 days |
| target_weekday_0 ... target_weekday_6 | one-hot weekday of the target day (0 = Monday) |
| day_of_month, days_to_month_end, is_month_end, is_payday_window | calendar of the target day |
| is_holiday, is_day_before_holiday, is_day_after_holiday | bank-holiday flags of the target day |
| year_sin, year_cos | sine and cosine of the day of the year (yearly seasonality) |

## Result files (`reports/tables`)

| file | content |
|---|---|
| forecasts.csv.gz | one row per forecast: `model`, `split` (dev/holdout), `fold`, `origin_date`, `target_date`, `horizon` (1-14), `series_id`, `y_true` (NaN if missing), `y_pred`, `mase_scale` |
| results_dev.csv, results_holdout.csv | `model`, `horizon_days` (1-7 / 1-14), `n_forecasts`, `MAE`, `RMSE`, `MASE`, `WAPE_%`, `bias_%` |
| tuning_dev_results.csv, models_selected.json | every candidate on the development windows; the chosen configuration per family |
| error_*.csv | error-analysis tables (bootstrap, windows, worst forecasts, hypotheses, sensitivity, season, event, per-ATM) |
| overfitting_*.csv | train/validation errors by Ridge penalty, tree size, iterations, L2 |
| cash_simulation.csv, cash_simulation_curves.csv | weekly refill simulation |
| eda_stats.json, evaluation_summary.json, timings.csv, test_report.xml | numbers behind the EDA, the evaluation run (compute seconds), task timings, the pytest result |
