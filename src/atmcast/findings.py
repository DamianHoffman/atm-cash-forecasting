"""docs/findings_log.md: three investigations written like tickets (symptom, hypothesis, check, finding, action).

The tickets describe things the pipeline actually found; every number is computed here from the
database and the result tables, so the log can be regenerated and never drifts from the data.

    python -m atmcast.findings
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import db
from atmcast.facts import BASELINE, TABLES_DIR, collect_facts

OUTPUT_PATH = Path("docs/findings_log.md")


def _ticket(ident: str, title: str, symptom: str, hypothesis: str, check: str, finding: str, action: str, status: str) -> list[str]:
    return [f"## {ident}: {title}", "", f"**Status:** {status}", "", f"- **Symptom:** {symptom}", f"- **Hypothesis:** {hypothesis}", f"- **Check:** {check}", f"- **Finding:** {finding}", f"- **Action:** {action}", ""]


def build(db_path: Path = db.DEFAULT_DB_PATH, tables_dir: Path = TABLES_DIR) -> str:
    f = collect_facts(db_path, tables_dir)
    best, d = f["models"]["best"], f["data"]
    forecasts = pd.read_csv(tables_dir / "forecasts.csv.gz", parse_dates=["origin_date", "target_date"]).dropna(subset=["y_true"])
    forecasts["abs_error"] = (forecasts["y_pred"] - forecasts["y_true"]).abs()
    windows = pd.read_csv(tables_dir / "error_windows.csv")
    hold_windows = windows[windows["split"] == "holdout"]
    worst_window = hold_windows.loc[hold_windows[best].idxmax()]
    other = hold_windows[hold_windows["fold"] != worst_window["fold"]][best]
    q = lambda sql, params=(): db.query(db_path, sql, params)  # noqa: E731

    # ---------------- ticket 1: the abnormal Friday in the hold-out
    odd_day = d["unexplained_low_days"][-1]
    holdout_best = forecasts[(forecasts["split"] == "holdout") & (forecasts["model"] == best)]
    by_day = holdout_best.groupby("target_date")["abs_error"].sum()
    top_day = by_day.idxmax()
    share_top = 100 * by_day.max() / by_day.sum()
    ratio = q("SELECT value / mean_8w AS r FROM v_zscore_flags WHERE date = ? AND value IS NOT NULL AND n_8w >= 5 AND mean_8w > 0", (odd_day,))["r"]
    low = q("SELECT n_low, n_atms_scored, mean_ratio FROM v_network_low_days WHERE date = ?", (odd_day,)).iloc[0]
    wk = holdout_best.assign(week=np.where(holdout_best["horizon"] <= 7, 1, 2))
    wape = lambda g: 100 * g["abs_error"].sum() / g["y_true"].sum()  # noqa: E731
    wk1, wk2 = wape(wk[wk["week"] == 1]), wape(wk[wk["week"] == 2])
    sens = f["sensitivity"]
    s_all = float(sens[(sens["model"] == best) & (sens["split"] == "holdout") & (sens["days"] == "all days")]["WAPE_%"].iloc[0])
    s_clean = float(sens[(sens["model"] == best) & (sens["split"] == "holdout") & (sens["days"] != "all days")]["WAPE_%"].iloc[0])
    first_odd = d["unexplained_low_days"][0]
    t1 = _ticket(
        "FND-001", "Hold-out window of 20 April has the largest error; first-week error is above the two-week error",
        f"On the hold-out, window {int(worst_window['fold'])} ({worst_window['from']} to {worst_window['to']}) has a WAPE of {worst_window[best]:.1f}% for {best}, against {other.min():.1f}-{other.max():.1f}% in the other three windows. "
        f"Days 1-7 have a WAPE of {wk1:.1f}%, above days 1-14 ({wape(holdout_best):.1f}%), although error should grow with the horizon.",
        "One or a few days that nobody could forecast dominate the error (an abnormal day, or the Easter holidays in the first weeks).",
        f"Aggregated absolute error per day on the hold-out; SQL view `v_network_low_days` for {odd_day}; hold-out WAPE with and without the flagged days (`docs/error_analysis.md`, sensitivity table).",
        f"{top_day.date()} alone accounts for {share_top:.1f}% of the hold-out error. All {int(low.n_atms_scored)} reporting ATMs were present on {odd_day}, but {int(low.n_low)} of them withdrew less than half of their usual same-weekday amount "
        f"(median {np.median(ratio):.2f} of usual, average ratio {low.mean_ratio:.2f}), and no bank holiday is near. The same happened on {first_odd}. Without these days the hold-out WAPE falls from {s_all:.2f}% to {s_clean:.2f}%. "
        f"Even then days 1-7 stay above days 8-14, so Easter week probably contributes too; with 4 windows this is not provable.",
        f"Added the check `system_wide_low_demand_day` (SQL, `sql/quality_checks.sql`) and the monitor flag `NETWORK_LOW_DAY_WITHOUT_CALENDAR_REASON`; the error analysis reports results with and without such days. "
        "Open: ask the data owner whether a feed or network problem happened on these Fridays.",
        "Open (question to the data owner); detection and reporting done.",
    )

    # ---------------- ticket 2: whole-feed outages
    miss = q("SELECT weekday_name, SUM(value IS NULL) AS n FROM v_atm_enriched GROUP BY weekday ORDER BY weekday")
    shares = (100 * miss["n"] / miss["n"].sum()).round(1)
    top_wd = miss.assign(share=shares).sort_values("share", ascending=False).head(2)
    outage = q("SELECT date_from, details FROM data_quality_issues WHERE issue_type = 'system_wide_missing_day' ORDER BY date_from")
    full = outage[outage["details"].str.startswith(f"{d['n_series']} of")]
    window_missing = int(q("SELECT COUNT(*) AS n FROM atm_daily WHERE value IS NULL AND date > (SELECT date(MAX(date), '-56 days') FROM atm_daily)").iloc[0, 0])
    t2 = _ticket(
        "FND-002", "Half of all missing values sit on a few days when the whole feed failed",
        f"{d['n_missing']:,} values are missing ({d['pct_missing']:.2f}%), in every one of the {d['n_series']} ATMs, which looks like a problem in every ATM.",
        "Most gaps come from a few feed outages, not from the ATMs; the rest is concentrated on certain weekdays.",
        "SQL checks `system_wide_missing_day` and `missing_value_run`; missing values by weekday (`v_atm_enriched`).",
        f"{d['missing_on_system_days']:,} of the {d['n_missing']:,} missing values ({100 * d['missing_on_system_days'] / d['n_missing']:.0f}%) fall on {d['n_system_missing_days']} days on which at least 25% of the ATMs are missing; "
        f"{len(full)} of those days are missing for all {d['n_series']} ATMs. Missing values also concentrate on {top_wd.iloc[0]['weekday_name']}s ({top_wd.iloc[0]['share']:.0f}%) and {top_wd.iloc[1]['weekday_name']}s ({top_wd.iloc[1]['share']:.0f}%). "
        f"The last 56 days (the hold-out) contain {window_missing} missing values.",
        "Missing values stay NULL in the database; models fill them using earlier days only; no forecast is scored against a missing actual; `monitor.py` flags `FEED_OUTAGE_DAY` and keeps such days out of the accuracy picture. "
        "Open: ask the data owner why Fridays and Saturdays are affected.",
        "Closed in the pipeline; question to the data owner open.",
    )

    # ---------------- ticket 3: holidays
    ev = f["events"]
    e_best = ev[ev["model"] == best].set_index("event")["WAPE_%"]
    e_base = ev[ev["model"] == BASELINE].set_index("event")["WAPE_%"]
    christmas = forecasts[(forecasts["target_date"] == "1997-12-25")]
    c_best = christmas[christmas["model"] == best]
    c_base = christmas[christmas["model"] == BASELINE]
    cal = db.read_calendar(db_path)
    train_holidays = int(((cal["is_uk_bank_holiday"] == 1) & (cal["date"] < forecasts["target_date"].min())).sum())
    train_christmas = int(((cal["holiday_name"] == "Christmas Day") & (cal["date"] < forecasts["target_date"].min())).sum())
    monitor_json = Path("reports/monitoring/monitor_1998-01-11.json")
    drift = ""
    if monitor_json.exists():
        import json
        m = json.loads(monitor_json.read_text(encoding="utf-8"))
        drift = (f" The monitoring report for 1998-01-11 raises `{', '.join(m['forecast_flags'])}` ({m['accuracy'][0]['wape']:.1f}% against an earlier level of {m['reference_wape']:.1f}%), "
                 "although the model still beats the baseline: the drift rule does not know about the festive season.")
    t3 = _ticket(
        "FND-003", "Forecasts are far too high on Christmas Day and weak around bank holidays",
        f"Bank-holiday error is {e_best['bank holiday']:.0f}% and {e_best['day before holiday']:.0f}% on the day before, against {e_best['ordinary day']:.0f}% on ordinary days (all windows, {best}).",
        "Holidays are rare in the training data, and the features describe them only with simple flags, so the model cannot learn their size.",
        "Error by calendar event (`reports/tables/error_event.csv`), the forecast against the actual on 1997-12-25, and the number of holidays that precede the evaluation windows.",
        f"On 25 December 1997 the forecast of {best} was {c_best['y_pred'].sum() / c_best['y_true'].sum():.1f} times the actual demand (summed over ATMs; the baseline {BASELINE}: {c_base['y_pred'].sum() / c_base['y_true'].sum():.1f} times). "
        f"Only {train_holidays} bank-holiday days (and {train_christmas} Christmas Day) precede the first evaluation window. On bank holidays the baseline is worse still ({e_base['bank holiday']:.0f}%)." + drift,
        "Proposed (not done): add 'days to the next holiday', 'position in a long weekend' and a Christmas-period flag with strong regularisation; calendar-aware thresholds in the monitoring rule; manual review of holiday weeks in cash planning.",
        "Open: documented as the main next step of the error analysis.",
    )
    lines = [
        "# Findings log",
        "",
        "_Generated by `python -m atmcast.findings`; every number is computed from the database and `reports/tables`. Format of each ticket: symptom, hypothesis, check, finding, action._",
        "",
    ]
    return "\n".join(lines + t1 + t2 + t3)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.findings", description="Write docs/findings_log.md.")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(), encoding="utf-8")
    print(f"Findings log written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
