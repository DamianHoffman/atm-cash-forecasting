"""Monitoring of the forecasting process for a chosen date.

For a date D the monitor reports three things, in a short Markdown file:

1. **Accuracy**: WAPE, MASE and bias of the production model, of the baseline and of the seasonal
   naive forecast over the 28 days that end on D (forecasts are compared with the actuals that
   arrived since).
2. **Drift flags** with fixed rules: MODEL_NOT_BETTER_THAN_BASELINE (28-day WAPE of the model >= the
   baseline's), ERROR_DRIFT (28-day WAPE more than 25% above its own earlier level) and BIAS
   (|bias| above 5%). The earlier level is the median of the rolling 28-day WAPE on days that end
   at least 28 days before D, so the reference never overlaps the window being judged.
3. **Data-quality checks** (SQL) on the last 14 days: missing values, whole-feed outages, zero
   streaks of 3+ days, extreme values (seasonally aware z-score) and network-wide low-demand days.

The thresholds are conventions to start with; Cash Management should calibrate them.

    python -m atmcast.monitor --date 1998-05-17
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import db

ARCHIVE_PATH = Path("reports/tables/forecasts.csv.gz")
MONITOR_DIR = Path("reports/monitoring")
WINDOW_DAYS = 28
DQ_DAYS = 14
DRIFT_FACTOR = 1.25
BIAS_LIMIT_PCT = 5.0
ZERO_STREAK_ALERT = 3
MIN_REFERENCE_POINTS = 14


@dataclass
class Accuracy:
    """Accuracy of one model over the rolling window."""

    model: str
    wape: float
    mase: float
    bias: float
    n: int


@dataclass
class MonitorResult:
    as_of: pd.Timestamp
    accuracy: list[Accuracy]
    reference_wape: float | None
    flags: list[str]
    quality: dict[str, pd.DataFrame] = field(default_factory=dict)
    quality_flags: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "ALERT" if self.flags else ("WARNING" if self.quality_flags else "OK")


def load_archive(path: Path = ARCHIVE_PATH) -> pd.DataFrame:
    """Forecast archive: one row per forecast with the actual that arrived later (rows without an actual are dropped)."""
    archive = pd.read_csv(path, parse_dates=["target_date"]).dropna(subset=["y_true", "y_pred"])
    archive["abs_error"] = (archive["y_pred"] - archive["y_true"]).abs()
    archive["scaled_error"] = archive["abs_error"] / archive["mase_scale"].where(archive["mase_scale"] > 0)
    return archive


def _daily(archive: pd.DataFrame, model: str) -> pd.DataFrame:
    part = archive[archive["model"] == model]
    return part.groupby("target_date").agg(
        abs_error=("abs_error", "sum"), actual=("y_true", "sum"), signed=("y_pred", "sum"),
        scaled=("scaled_error", "sum"), n=("abs_error", "size"),
    ).sort_index()


def rolling_wape_series(archive: pd.DataFrame, model: str, window: int = WINDOW_DAYS) -> pd.Series:
    """Rolling WAPE ending on each day (only days with a complete window of consecutive dates)."""
    daily = _daily(archive, model)
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    num = daily["abs_error"].rolling(window, min_periods=window).sum()
    den = daily["actual"].rolling(window, min_periods=window).sum()
    return (100 * num / den).dropna()


def window_accuracy(archive: pd.DataFrame, model: str, as_of: pd.Timestamp, window: int = WINDOW_DAYS) -> Accuracy:
    """WAPE, MASE and bias of ``model`` over the ``window`` days ending on ``as_of``."""
    start = as_of - pd.Timedelta(days=window - 1)
    part = archive[(archive["model"] == model) & (archive["target_date"] >= start) & (archive["target_date"] <= as_of)]
    if part["target_date"].nunique() < window:
        raise ValueError(f"The archive has no complete {window}-day window ending on {as_of.date()}.")
    return Accuracy(
        model=model, wape=float(100 * part["abs_error"].sum() / part["y_true"].sum()),
        mase=float(part["scaled_error"].mean()), bias=float(100 * (part["y_pred"] - part["y_true"]).sum() / part["y_true"].sum()), n=len(part),
    )


def drift_flags(archive: pd.DataFrame, model: str, baseline: str, as_of: pd.Timestamp) -> tuple[list[Accuracy], float | None, list[str]]:
    """Accuracy over the window, the earlier reference level and the drift flags."""
    accuracy = [window_accuracy(archive, m, as_of) for m in (model, baseline, "seasonal_naive_7") if m in set(archive["model"])]
    current, base = accuracy[0], accuracy[1]
    earlier = rolling_wape_series(archive, model)
    earlier = earlier[earlier.index <= as_of - pd.Timedelta(days=WINDOW_DAYS)]
    reference = float(earlier.median()) if len(earlier) >= MIN_REFERENCE_POINTS else None
    flags = []
    if current.wape >= base.wape:
        flags.append("MODEL_NOT_BETTER_THAN_BASELINE")
    if reference is not None and current.wape > DRIFT_FACTOR * reference:
        flags.append("ERROR_DRIFT")
    if abs(current.bias) > BIAS_LIMIT_PCT:
        flags.append("BIAS")
    return accuracy, reference, flags


def data_quality_checks(db_path: Path, as_of: pd.Timestamp, days: int = DQ_DAYS) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """SQL checks on the last ``days`` days up to ``as_of``: missing, feed outages, zero streaks, extreme values."""
    start, end = (as_of - pd.Timedelta(days=days - 1)).strftime("%Y-%m-%d"), as_of.strftime("%Y-%m-%d")
    n_atms = int(db.query(db_path, "SELECT COUNT(DISTINCT series_id) AS n FROM atm_daily").iloc[0, 0])
    checks = {
        "missing_values": db.query(
            db_path, "SELECT series_id, COUNT(*) AS missing_days FROM atm_daily WHERE value IS NULL AND date BETWEEN ? AND ? "
                     "GROUP BY series_id ORDER BY missing_days DESC, series_id", (start, end)),
        "feed_outage_days": db.query(
            db_path, "SELECT date, SUM(value IS NULL) AS atms_missing FROM atm_daily WHERE date BETWEEN ? AND ? "
                     "GROUP BY date HAVING SUM(value IS NULL) * 4 >= ?", (start, end, n_atms)),
        "zero_streaks": db.query(
            db_path,
            "WITH numbered AS (SELECT series_id, date, value, ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date) AS rn "
            "FROM atm_daily WHERE date BETWEEN date(?, '-14 days') AND ?), "
            "flagged AS (SELECT series_id, date, rn - ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY date) AS grp FROM numbered WHERE value = 0) "
            "SELECT series_id, MIN(date) AS streak_from, MAX(date) AS streak_to, COUNT(*) AS days FROM flagged "
            "GROUP BY series_id, grp HAVING COUNT(*) >= ? AND MAX(date) >= ? ORDER BY days DESC",
            (start, end, ZERO_STREAK_ALERT, start)),
        "extreme_values": db.query(
            db_path, "SELECT series_id, date, ROUND(value, 2) AS value, ROUND(mean_8w, 2) AS usual_same_weekday, ROUND(z_score, 1) AS z_score "
                     "FROM v_zscore_flags WHERE is_anomaly = 1 AND date BETWEEN ? AND ? ORDER BY ABS(z_score) DESC LIMIT 10", (start, end)),
        "network_low_days": db.query(
            db_path, "SELECT date, weekday_name, n_low, n_atms_scored, ROUND(mean_ratio, 2) AS mean_ratio, "
                     "CASE WHEN is_uk_bank_holiday + is_day_before_holiday + is_day_after_holiday > 0 THEN 'bank-holiday context' ELSE 'NO calendar reason' END AS context "
                     "FROM v_network_low_days WHERE date BETWEEN ? AND ? AND share_low >= 0.5 AND n_atms_scored >= ? ORDER BY date", (start, end, n_atms // 4)),
    }
    flags = []
    if len(checks["feed_outage_days"]):
        flags.append("FEED_OUTAGE_DAY")
    if len(checks["zero_streaks"]):
        flags.append("ZERO_STREAK")
    if int((checks["missing_values"]["missing_days"] >= 3).sum()) if len(checks["missing_values"]) else 0:
        flags.append("ATM_WITH_3_PLUS_MISSING_DAYS")
    if len(checks["extreme_values"]):
        flags.append("EXTREME_VALUES")
    if int((checks["network_low_days"]["context"] == "NO calendar reason").sum()) if len(checks["network_low_days"]) else 0:
        flags.append("NETWORK_LOW_DAY_WITHOUT_CALENDAR_REASON")
    return checks, flags


def monitor(as_of: str | pd.Timestamp, model: str, db_path: Path = db.DEFAULT_DB_PATH, archive_path: Path = ARCHIVE_PATH,
            baseline: str = "mean_same_weekday_4w") -> MonitorResult:
    """Run all checks for one date."""
    day = pd.Timestamp(as_of)
    accuracy, reference, flags = drift_flags(load_archive(archive_path), model, baseline, day)
    quality, quality_flags = data_quality_checks(db_path, day)
    return MonitorResult(day, accuracy, reference, flags, quality, quality_flags)


ACTIONS = {
    "MODEL_NOT_BETTER_THAN_BASELINE": "The model is not beating the simple baseline: use the baseline forecast until the cause is understood.",
    "ERROR_DRIFT": "Error is clearly above its usual level: check the data-quality flags below and the calendar (holidays) for the window.",
    "BIAS": "Forecasts are systematically too high or too low: re-check the cash buffer and the recent level of the ATMs.",
    "FEED_OUTAGE_DAY": "Many ATMs have no value on the same day: ask the data owner; keep the day out of the accuracy average.",
    "ZERO_STREAK": "An ATM reports zero for 3+ days: check whether it is out of service (not a forecasting problem).",
    "ATM_WITH_3_PLUS_MISSING_DAYS": "An ATM has repeated missing values: check its data feed.",
    "EXTREME_VALUES": "Unusually high or low values against the ATM's own same-weekday history: check for events or errors.",
    "NETWORK_LOW_DAY_WITHOUT_CALENDAR_REASON": "Almost all ATMs dropped at once and no bank holiday explains it: ask the data owner; exclude the day from accuracy tracking.",
}


def to_markdown(result: MonitorResult, model: str) -> str:
    """Short Markdown report."""
    rows = pd.DataFrame([{"model": a.model, "WAPE_%": a.wape, "MASE": a.mase, "bias_%": a.bias, "forecasts": a.n} for a in result.accuracy])
    lines = [
        f"# Forecast monitoring report: {result.as_of.date()}",
        "",
        f"**Status: {result.status}**" + (f" (forecast flags: {', '.join(result.flags)})" if result.flags else "")
        + (f" (data flags: {', '.join(result.quality_flags)})" if result.quality_flags else ""),
        "",
        f"## 1. Accuracy over the 28 days ending {result.as_of.date()}",
        "",
        rows.to_markdown(index=False, floatfmt=".2f"),
        "",
        (f"Earlier level of the 28-day WAPE of `{model}` (median over windows that ended at least 28 days before): {result.reference_wape:.2f}%. "
         f"Drift rule: alert if the current value exceeds {DRIFT_FACTOR:.2f} x that level." if result.reference_wape is not None
         else "Not enough earlier history for a reference level (the ERROR_DRIFT rule needs at least 14 earlier windows)."),
        "",
        "Rules: MODEL_NOT_BETTER_THAN_BASELINE = model WAPE >= baseline WAPE; ERROR_DRIFT = model WAPE > 1.25 x its earlier level; "
        f"BIAS = |bias| > {BIAS_LIMIT_PCT:g}%.",
        "",
        f"## 2. Data-quality checks, last {DQ_DAYS} days",
        "",
    ]
    names = {"missing_values": "ATMs with missing values", "feed_outage_days": "Days with at least 25% of the ATMs missing",
             "zero_streaks": f"Zero streaks of {ZERO_STREAK_ALERT}+ days", "extreme_values": "Extreme values (|z| >= 4 vs the previous 8 same weekdays)",
             "network_low_days": "Network-wide low-demand days"}
    for key, title in names.items():
        table = result.quality[key]
        lines += [f"**{title}:** " + ("none" if table.empty else f"{len(table)} found"), ""]
        if not table.empty:
            lines += [table.head(10).to_markdown(index=False), ""]
    actions = [ACTIONS[f] for f in result.flags + result.quality_flags]
    lines += ["## 3. Suggested actions", ""] + ([f"- {a}" for a in actions] if actions else ["- Nothing to do."]) + [""]
    return "\n".join(lines)


def write_report(result: MonitorResult, model: str, out_dir: Path = MONITOR_DIR) -> Path:
    """Write the Markdown report and a JSON copy; return the Markdown path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"monitor_{result.as_of.date()}.md"
    path.write_text(to_markdown(result, model), encoding="utf-8")
    payload = {"as_of": str(result.as_of.date()), "status": result.status, "forecast_flags": result.flags, "data_flags": result.quality_flags,
               "accuracy": [a.__dict__ for a in result.accuracy], "reference_wape": result.reference_wape}
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.monitor", description="Monitoring report for one date.")
    parser.add_argument("--date", required=True, help="the day the report is for, e.g. 1998-05-17")
    parser.add_argument("--model", default="hgb_direct")
    parser.add_argument("--baseline", default="mean_same_weekday_4w")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB_PATH)
    parser.add_argument("--archive", type=Path, default=ARCHIVE_PATH)
    args = parser.parse_args(argv)
    result = monitor(args.date, args.model, args.db, args.archive, args.baseline)
    path = write_report(result, args.model)
    print(f"{result.status}: report written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
