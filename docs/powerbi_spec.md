# Power BI report: step-by-step specification

Status: **a specification, not a built report.** It was not built or tested in Power BI Desktop by its author; follow it and reconcile the numbers as described in step 7. Data: `python -m atmcast powerbi` writes seven CSV files to `reports/powerbi/` (dates as `yyyy-mm-dd`, decimal point).

## 1. Load the data (Power Query)

`Home > Get data > Text/CSV`, one query per file, then `Transform data`:

| query | file | key columns and types |
|---|---|---|
| dim_calendar | dim_calendar.csv | `date` Date; `weekday`, `month`, `year`, `day_of_month` Whole number; flags (`is_weekend`, `is_month_end`, `is_payday_window`, `is_uk_bank_holiday`, `is_day_before_holiday`, `is_day_after_holiday`) Whole number; `holiday_name`, `weekday_name` Text |
| dim_atm | dim_atm.csv | `series_id` Text; `atm_number` Whole number; `mean_demand` Decimal; `n_missing`, `n_zero`, `has_level_shift` Whole number |
| fact_actuals | fact_actuals.csv | `series_id` Text; `date` Date; `value` Decimal (empty = missing) |
| fact_forecast | fact_forecast.csv | `model`, `split`, `series_id`, `week_in_window`, `weekday_name` Text; `fold`, `horizon` Whole number; `origin_date`, `target_date` Date; `y_true`, `y_pred`, `error`, `abs_error`, `scaled_error`, `mase_scale` Decimal |
| fact_quality_issues | fact_quality_issues.csv | `date_from`, `date_to` Date; `issue_type`, `details`, `decision` Text; `n_days` Whole number |
| results_models | results_models.csv | `model`, `horizon_days`, `split` Text; metrics Decimal |
| monitor_rolling_wape | monitor_rolling_wape.csv | `date` Date; `model` Text; `rolling_28d_wape_%` Decimal |

Use `Using Locale... > English (United States)` when changing the type of date and decimal columns so that the dot is read as the decimal separator. In `fact_forecast` rename nothing; keep the column names. Close and apply.

## 2. Model (Model view)

Mark `dim_calendar` as a date table (`Table tools > Mark as date table`, column `date`). Create these relationships (many-to-one, single direction, from the fact to the dimension):

- `fact_forecast[target_date]` -> `dim_calendar[date]`
- `fact_forecast[series_id]` -> `dim_atm[series_id]`
- `fact_actuals[date]` -> `dim_calendar[date]`; `fact_actuals[series_id]` -> `dim_atm[series_id]`
- `fact_quality_issues[series_id]` -> `dim_atm[series_id]` (system-wide issues have no ATM and stay blank)
- `monitor_rolling_wape[date]` -> `dim_calendar[date]`
- `results_models` stays unrelated.

## 3. Calculated column (in `fact_forecast`)

```dax
Event =
SWITCH (
    TRUE (),
    fact_forecast[is_uk_bank_holiday] = 1, "bank holiday",
    fact_forecast[is_day_before_holiday] = 1, "day before holiday",
    fact_forecast[is_day_after_holiday] = 1, "day after holiday",
    MONTH ( fact_forecast[target_date] ) = 12 && DAY ( fact_forecast[target_date] ) >= 20, "Christmas period (20-31 Dec)",
    "ordinary day"
)
```

Add `is_uk_bank_holiday`, `is_day_before_holiday` and `is_day_after_holiday` to `fact_forecast` first if they are not there: they are included in the exported file. Add `Relative error = DIVIDE ( fact_forecast[abs_error], RELATED ( dim_atm[mean_demand] ) )` (error in units of the ATM's average demand).

## 4. Measures (table `_Measures`, created with `Enter data`)

```dax
Forecasts = COUNTROWS ( FILTER ( fact_forecast, NOT ISBLANK ( fact_forecast[y_true] ) ) )
Actual sum = SUM ( fact_forecast[y_true] )
Forecast sum = SUM ( fact_forecast[y_pred] )
Abs error sum = SUM ( fact_forecast[abs_error] )
Error sum = SUM ( fact_forecast[error] )
WAPE = DIVIDE ( [Abs error sum], [Actual sum] )
Bias % = DIVIDE ( [Error sum], [Actual sum] )
MAE = DIVIDE ( [Abs error sum], [Forecasts] )
RMSE = SQRT ( DIVIDE ( SUMX ( fact_forecast, fact_forecast[error] ^ 2 ), [Forecasts] ) )
MASE = AVERAGE ( fact_forecast[scaled_error] )
WAPE baseline = CALCULATE ( [WAPE], fact_forecast[model] = "mean_same_weekday_4w" )
Improvement vs baseline = 1 - DIVIDE ( [WAPE], [WAPE baseline] )
WAPE 28d =
VAR LastDay = MAX ( dim_calendar[date] )
RETURN CALCULATE ( [WAPE], DATESINPERIOD ( dim_calendar[date], LastDay, -28, DAY ) )
Missing days = COUNTROWS ( FILTER ( fact_actuals, ISBLANK ( fact_actuals[value] ) ) )
Drift threshold =
VAR LastDay = MAX ( dim_calendar[date] )
RETURN 1.25 * CALCULATE (
    MEDIAN ( monitor_rolling_wape[rolling_28d_wape_%] ),
    FILTER ( ALL ( dim_calendar[date] ), dim_calendar[date] <= LastDay - 28 ),
    monitor_rolling_wape[model] = "hgb_direct"
)
```

Set formats: `WAPE`, `Bias %`, `Improvement vs baseline` as percentage with one decimal (note that the exported `rolling_28d_wape_%` is already in percent, so divide by 100 where it is combined with `WAPE`).

## 5. Report pages

**Page 1, "Overview".** Slicers: `split` (default `holdout`), `week_in_window`, `model`. Cards: `WAPE`, `MASE`, `Bias %`, `Improvement vs baseline`. Clustered bar chart: axis `fact_forecast[model]`, value `WAPE`, sorted ascending. Line chart: axis `fact_forecast[horizon]`, legend `model`, value `WAPE`. Line chart "Actual vs forecast": axis `dim_calendar[date]`, values `Actual sum` and `Forecast sum`, visual-level filter `model = hgb_direct`, slicer on `dim_atm[series_id]` (and a view without a slicer for the whole network).

**Page 2, "Error analysis".** Matrix: rows `fact_forecast[weekday_name]`, columns `Event`, value `WAPE` (conditional formatting: colour scale). Table "Worst 20 forecasts": columns `series_id`, `target_date`, `horizon`, `y_true`, `y_pred`, `Relative error`; visual filter Top N = 20 by `Relative error`, model = `hgb_direct`. Scatter: x `dim_atm[mean_demand]`, y `WAPE`, details `dim_atm[series_id]`, size `Actual sum`. Bar chart: `WAPE` by `series_id`, Top N = 15.

**Page 3, "Data quality and monitoring".** Bar chart: count of `fact_quality_issues` rows by `issue_type`. Table: `date_from`, `details`, `decision` filtered to `issue_type = system_wide_low_demand_day`. Line chart: axis `dim_calendar[date]`, values `monitor_rolling_wape[rolling_28d_wape_%]` by `model`, plus a constant line from `Drift threshold`. Matrix: rows `dim_atm[series_id]`, columns `dim_calendar[month]`, value `Missing days` (colour scale).

## 6. Formatting

One colour per model across all pages (best model = amber, baselines = grey/blue), titles that state the message (for example "Gradient boosting has the lowest error"), axis titles with units, no 3-D charts, a text box on every page with the data source and the 1990s-data limitation.

## 7. Reconcile before publishing

With `split = holdout` and `horizon` 1-14 the report must show the numbers in `reports/tables/results_holdout.csv` (WAPE, MAE, MASE, bias; `Forecasts` = 6,216 for each model). Differences point to a type or locale problem in step 1.
