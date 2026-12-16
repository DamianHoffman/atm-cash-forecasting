"""One place that collects every number used in reports, slides, the Excel workbook and results_summary.md.

All values are read from the database and from the tables written by the pipeline
(``reports/tables``); nothing is typed in by hand. If a table is missing the function raises, so a
report can never be built from stale or invented numbers.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import db

TABLES_DIR = Path("reports/tables")
BASELINE = "mean_same_weekday_4w"
SEASONAL = "seasonal_naive_7"
MODEL_ORDER = ["naive", SEASONAL, BASELINE, "ets_holt_winters", "ridge_direct", "hgb_direct"]
DISPLAY_NAMES = {
    "naive": "Repeat yesterday",
    SEASONAL: "Same weekday last week",
    BASELINE: "Same weekday, 4-week average",
    "ets_holt_winters": "Holt-Winters (ETS)",
    "ridge_direct": "Ridge regression",
    "hgb_direct": "Gradient boosting",
}


def best_model(tables_dir: Path = TABLES_DIR) -> str:
    """Model with the lowest development WAPE over days 1-14 (the rule fixed before the hold-out was used)."""
    dev = pd.read_csv(tables_dir / "results_dev.csv")
    dev14 = dev[dev["horizon_days"] == "1-14"]
    return str(dev14.loc[dev14["WAPE_%"].idxmin(), "model"])


def _read(tables_dir: Path, name: str) -> pd.DataFrame:
    path = tables_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the earlier pipeline steps first (python -m atmcast all).")
    return pd.read_csv(path)


def _row(table: pd.DataFrame, model: str, group: str) -> pd.Series:
    return table[(table["model"] == model) & (table["horizon_days"] == group)].iloc[0]


def collect_facts(db_path: Path = db.DEFAULT_DB_PATH, tables_dir: Path = TABLES_DIR) -> dict:
    """Return a nested dictionary of facts computed by the pipeline."""
    q = lambda sql: db.query(db_path, sql)  # noqa: E731
    base = q("SELECT COUNT(DISTINCT series_id) AS n_series, COUNT(DISTINCT date) AS n_days, COUNT(*) AS n_rows, MIN(date) AS first_day, "
             "MAX(date) AS last_day, SUM(value IS NULL) AS n_missing, SUM(value = 0) AS n_zero FROM atm_daily").iloc[0]
    source = q("SELECT value FROM dataset_info WHERE key = 'source'")["value"].iloc[0]
    issues = q("SELECT issue_type, COUNT(*) AS episodes, SUM(n_days) AS days FROM data_quality_issues GROUP BY issue_type").set_index("issue_type")
    unexplained = q("SELECT date_from FROM data_quality_issues WHERE issue_type = 'system_wide_low_demand_day' AND decision LIKE '%NOT explained%' ORDER BY date_from")["date_from"].tolist()
    system_missing = q("SELECT date_from FROM data_quality_issues WHERE issue_type = 'system_wide_missing_day'")
    on_system = int(q("SELECT COUNT(*) AS n FROM atm_daily WHERE value IS NULL AND date IN (SELECT date_from FROM data_quality_issues WHERE issue_type = 'system_wide_missing_day')").iloc[0, 0])

    def count(kind: str, column: str = "episodes") -> int:
        return int(issues.loc[kind, column]) if kind in issues.index else 0

    dev, hold = _read(tables_dir, "results_dev.csv"), _read(tables_dir, "results_holdout.csv")
    selected = json.loads((tables_dir / "models_selected.json").read_text(encoding="utf-8"))
    summary = json.loads((tables_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    dev14 = dev[dev["horizon_days"] == "1-14"]
    best = str(dev14.loc[dev14["WAPE_%"].idxmin(), "model"])  # chosen on development windows only

    def improvement(table: pd.DataFrame, versus: str, group: str, metric: str) -> float:
        return float(100 * (1 - _row(table, best, group)[metric] / _row(table, versus, group)[metric]))

    forecasts = pd.read_csv(tables_dir / "forecasts.csv.gz", parse_dates=["origin_date", "target_date"], usecols=["split", "fold", "target_date", "origin_date", "model", "y_true"])
    window = forecasts[forecasts["model"] == best]
    spans = {split: (g["target_date"].min().date().isoformat(), g["target_date"].max().date().isoformat()) for split, g in window.groupby("split")}
    scored_per_split = {split: int(g["y_true"].notna().sum()) for split, g in window.groupby("split")}

    boot = _read(tables_dir, "error_bootstrap.csv")
    season = _read(tables_dir, "error_season.csv").set_index("period")
    events = _read(tables_dir, "error_event.csv")
    sens = _read(tables_dir, "error_sensitivity.csv")
    hyp = _read(tables_dir, "error_hypotheses.csv").set_index("id")
    cash = _read(tables_dir, "cash_simulation_curves.csv")
    headline = _read(tables_dir, "cash_simulation.csv")

    def idle_at(model: str, target: float) -> float:
        from atmcast.simulate import idle_at_stock_out
        return idle_at_stock_out(cash[cash["model"] == model], target)

    junit = tables_dir / "test_report.xml"
    n_tests = None
    if junit.exists():
        suite = ET.parse(junit).getroot()
        suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
        n_tests = {"total": int(suite.get("tests")), "failures": int(suite.get("failures")) + int(suite.get("errors")), "skipped": int(suite.get("skipped"))}

    full = pd.read_csv(tables_dir / "forecasts.csv.gz", parse_dates=["target_date"])
    xmas = full[(full["target_date"] == "1997-12-25") & (full["model"] == best)].dropna(subset=["y_true"])
    xmas_ratio = float(xmas["y_pred"].sum() / xmas["y_true"].sum()) if len(xmas) else float("nan")

    return {
        "data": {"source": source, "n_series": int(base.n_series), "n_days": int(base.n_days), "n_rows": int(base.n_rows), "first_day": base.first_day, "last_day": base.last_day,
                 "n_missing": int(base.n_missing), "pct_missing": float(100 * base.n_missing / base.n_rows), "n_zero": int(base.n_zero),
                 "n_outlier_high": count("outlier_high"), "n_outlier_low": count("outlier_low"), "n_level_shift_episodes": count("level_shift"),
                 "n_system_missing_days": len(system_missing), "missing_on_system_days": on_system,
                 "n_zero_streaks": count("zero_streak"), "n_zero_runs_short": count("zero_run_short"), "unexplained_low_days": unexplained},
        "validation": {"n_dev_origins": summary["n_dev_folds"], "n_holdout_origins": summary["n_holdout_folds"], "n_origins": summary["n_folds"], "window_days": 14,
                       "spans": spans, "scored_forecasts": scored_per_split},
        "models": {"best": best, "selected": selected, "dev": dev, "holdout": hold},
        "improvement": {
            "holdout": {g: {m: {"WAPE": improvement(hold, v, g, "WAPE_%"), "MASE": improvement(hold, v, g, "MASE")} for m, v in (("seasonal", SEASONAL), ("mean4", BASELINE), ("ets", "ets_holt_winters"))} for g in ("1-7", "1-14")},
            "dev": {g: {m: {"WAPE": improvement(dev, v, g, "WAPE_%"), "MASE": improvement(dev, v, g, "MASE")} for m, v in (("seasonal", SEASONAL), ("mean4", BASELINE), ("ets", "ets_holt_winters"))} for g in ("1-7", "1-14")},
        },
        "bootstrap": boot, "season": season, "events": events, "sensitivity": sens, "hypotheses": hyp,
        "cash": {"headline": headline, "curves": cash,
                 "idle_at_5": {m: idle_at(m, 5.0) for m in MODEL_ORDER}, "idle_at_10": {m: idle_at(m, 10.0) for m in MODEL_ORDER}},
        "tests": n_tests,
        "runtime": {"final_models_s": summary["compute_seconds_final_models"], "all_candidates_s": summary["compute_seconds_all_tuning_candidates"], "ets_fallbacks": summary["ets_fallbacks"]},
        "christmas_day_forecast_over_actual": xmas_ratio,
    }
