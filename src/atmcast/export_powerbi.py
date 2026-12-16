"""Export flat CSV files for a Power BI report (see docs/powerbi_spec.md).

    python -m atmcast.export_powerbi

Writes to ``reports/powerbi``: dim_atm, dim_calendar, fact_actuals, fact_forecast, fact_quality_issues,
results_models and monitor_rolling_wape. Dates are ISO text (yyyy-mm-dd) and the decimal separator is a dot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import db, monitor
from atmcast.facts import BASELINE, SEASONAL, TABLES_DIR, best_model

OUT_DIR = Path("reports/powerbi")


def export(db_path: Path = db.DEFAULT_DB_PATH, tables_dir: Path = TABLES_DIR, out_dir: Path = OUT_DIR) -> list[Path]:
    """Write all CSV files and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    forecasts = pd.read_csv(tables_dir / "forecasts.csv.gz", parse_dates=["origin_date", "target_date"])
    calendar = db.read_calendar(db_path)

    atm = db.query(db_path, "SELECT series_id, n_missing, n_zero, ROUND(mean_value, 3) AS mean_demand FROM v_atm_summary")
    shifts = set(db.query(db_path, "SELECT DISTINCT series_id FROM data_quality_issues WHERE issue_type = 'level_shift'")["series_id"])
    atm["atm_number"] = atm["series_id"].str[1:].astype(int)
    atm["has_level_shift"] = atm["series_id"].isin(shifts).astype(int)
    atm = atm.sort_values("atm_number")[["series_id", "atm_number", "mean_demand", "n_missing", "n_zero", "has_level_shift"]]

    keep = ["date", "weekday", "weekday_name", "is_weekend", "day_of_month", "month", "year", "is_month_end", "is_payday_window", "is_uk_bank_holiday", "holiday_name",
            "is_day_before_holiday", "is_day_after_holiday"]
    calendar_out = calendar[keep].assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))

    actuals = db.query(db_path, "SELECT series_id, date, value FROM atm_daily ORDER BY series_id, date")

    fact = forecasts.merge(calendar[["date", "is_uk_bank_holiday", "is_day_before_holiday", "is_day_after_holiday", "weekday_name"]].rename(columns={"date": "target_date"}), on="target_date", how="left")
    fact["error"] = fact["y_pred"] - fact["y_true"]
    fact["abs_error"] = fact["error"].abs()
    fact["scaled_error"] = fact["abs_error"] / fact["mase_scale"].where(fact["mase_scale"] > 0)
    fact["week_in_window"] = np.where(fact["horizon"] <= 7, "week 1", "week 2")
    for column in ("origin_date", "target_date"):
        fact[column] = fact[column].dt.strftime("%Y-%m-%d")

    issues = db.query(db_path, "SELECT issue_id, series_id, date_from, date_to, issue_type, n_days, details, decision FROM data_quality_issues")
    results = pd.concat([pd.read_csv(tables_dir / f"results_{split}.csv").assign(split=split) for split in ("dev", "holdout")], ignore_index=True)

    archive = monitor.load_archive(tables_dir / "forecasts.csv.gz")
    rolling = pd.concat([monitor.rolling_wape_series(archive, model).rename("rolling_28d_wape_%").rename_axis("date").reset_index().assign(model=model)
                         for model in (best_model(tables_dir), BASELINE, SEASONAL)], ignore_index=True)
    rolling["date"] = rolling["date"].dt.strftime("%Y-%m-%d")

    paths = []
    for name, frame in (("dim_atm", atm), ("dim_calendar", calendar_out), ("fact_actuals", actuals), ("fact_forecast", fact), ("fact_quality_issues", issues),
                        ("results_models", results), ("monitor_rolling_wape", rolling)):
        path = out_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.export_powerbi", description="Export CSV files for Power BI.")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    for path in export(out_dir=args.out):
        print(f"{path}  ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
