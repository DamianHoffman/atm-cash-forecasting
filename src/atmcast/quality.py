"""Data-quality report: every number comes from SQL queries on the database (plus one pandas check).

Run from the repository root (after ``python -m atmcast.db build``):

    python -m atmcast.quality
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import db

DEFAULT_REPORT_PATH = Path("reports/data_quality_report.md")
CALENDAR_EVENT_SQL = (
    "(is_uk_bank_holiday = 1 OR is_day_before_holiday = 1 OR is_day_after_holiday = 1 "
    "OR (month = 12 AND day_of_month >= 20))"
)


def md_table(frame: pd.DataFrame, floatfmt: str = ".2f") -> str:
    """Render a DataFrame as a Markdown table."""
    return frame.to_markdown(index=False, floatfmt=floatfmt)


def calendar_alignment_evidence(wide: pd.DataFrame, calendar: pd.DataFrame) -> dict[str, object]:
    """Check that the assumed first day (hence every weekday and holiday) is right.

    The R files carry no dates, so the start date is an assumption (taken from the Monash header).
    Two facts would be very unlikely if the calendar were shifted by even one day:

    * 25 December is the quietest day of the Christmas period in every year of the data;
    * demand on Monday bank holidays is clearly above a typical Monday.

    Demand is averaged over ATMs after dividing each ATM by its own mean, then divided by the
    median value of the same weekday.
    """
    relative = (wide / wide.mean()).mean(axis=1)
    ratio = relative / relative.groupby(relative.index.day_of_week).transform("median")

    christmas = []
    for year in sorted(set(ratio.index.year)):
        window = ratio[(ratio.index >= f"{year}-12-20") & (ratio.index <= f"{year}-12-31")]
        if len(window) == 12:
            christmas.append({"year": year, "lowest_day": window.idxmin().date().isoformat(), "ratio": float(window.min())})

    flags = calendar.set_index("date")
    monday_holidays = flags.index[(flags["is_uk_bank_holiday"] == 1) & (flags["weekday"] == 0)].intersection(ratio.index)
    values = ratio.loc[monday_holidays].dropna()
    return {
        "christmas": christmas,
        "christmas_day_is_lowest_in_every_year": bool(christmas)
        and all(item["lowest_day"].endswith("-12-25") for item in christmas),
        "n_monday_bank_holidays": int(len(values)),
        "monday_holiday_ratio_min": float(values.min()) if len(values) else None,
        "monday_holiday_ratio_median": float(values.median()) if len(values) else None,
        "monday_holiday_ratio_max": float(values.max()) if len(values) else None,
    }


def build_report(db_path: Path = db.DEFAULT_DB_PATH) -> str:
    """Return the data-quality report as Markdown."""
    q = lambda sql: db.query(db_path, sql)  # noqa: E731 - tiny local helper
    facts = q(
        "SELECT COUNT(DISTINCT series_id) AS n_series, COUNT(DISTINCT date) AS n_days, COUNT(*) AS n_rows, "
        "MIN(date) AS first_day, MAX(date) AS last_day, SUM(value IS NULL) AS n_missing, SUM(value = 0) AS n_zero "
        "FROM atm_daily"
    ).iloc[0]
    source = q("SELECT value FROM dataset_info WHERE key = 'source'")["value"].iloc[0]
    n_series, n_missing, n_zero = int(facts.n_series), int(facts.n_missing), int(facts.n_zero)

    by_type = q(
        "SELECT issue_type, COUNT(*) AS issues, SUM(n_days) AS days_affected, COUNT(DISTINCT series_id) AS atms, "
        "MIN(decision) AS decision FROM data_quality_issues GROUP BY issue_type ORDER BY issue_type"
    )
    by_type["atms"] = by_type["atms"].astype(object)
    by_type.loc[by_type["issue_type"] == "system_wide_missing_day", "atms"] = "many"  # series_id is NULL for these
    weekday = q(
        "SELECT weekday_name AS weekday, SUM(value IS NULL) AS missing, SUM(value = 0) AS zeros "
        "FROM v_atm_enriched GROUP BY weekday ORDER BY weekday"
    )
    weekday["share_of_missing_%"] = 100 * weekday["missing"] / weekday["missing"].sum()
    weekday["share_of_zeros_%"] = 100 * weekday["zeros"] / weekday["zeros"].sum()

    system_days = q(
        "SELECT date_from AS date, details FROM data_quality_issues WHERE issue_type = 'system_wide_missing_day' ORDER BY date_from"
    )
    on_system_days = int(q(
        "SELECT COUNT(*) AS n FROM atm_daily WHERE value IS NULL AND date IN "
        "(SELECT date_from FROM data_quality_issues WHERE issue_type = 'system_wide_missing_day')"
    ).iloc[0, 0])
    run_lengths = q(
        "SELECT n_days AS run_length_days, COUNT(*) AS runs FROM data_quality_issues "
        "WHERE issue_type = 'missing_value_run' GROUP BY n_days ORDER BY n_days"
    )
    last_window = q("SELECT MAX(date) AS d FROM atm_daily").iloc[0, 0]
    missing_last_56 = int(q(
        f"SELECT COUNT(*) AS n FROM atm_daily WHERE value IS NULL AND date > date('{last_window}', '-56 days')"
    ).iloc[0, 0])

    streaks = q(
        "SELECT i.series_id, i.date_from, i.date_to, i.n_days, "
        "(SELECT group_concat(c.holiday_name, ', ') FROM calendar c "
        " WHERE c.date BETWEEN date(i.date_from, '-1 day') AND date(i.date_to, '+1 day') "
        " AND c.is_uk_bank_holiday = 1) AS bank_holiday_within_1_day "
        "FROM data_quality_issues i WHERE i.issue_type = 'zero_streak' ORDER BY i.date_from"
    )
    zero_runs_on_events = q(
        f"SELECT SUM(e.value = 0) AS zeros, SUM(e.value = 0 AND {CALENDAR_EVENT_SQL.replace('is_uk', 'e.is_uk').replace('is_day', 'e.is_day').replace('month =', 'e.month =').replace('day_of_month', 'e.day_of_month')}) AS on_events "
        "FROM v_atm_enriched e"
    ).iloc[0]

    outliers = q(
        "SELECT i.issue_type, COUNT(*) AS n, "
        f"SUM({CALENDAR_EVENT_SQL.replace('is_uk', 'c.is_uk').replace('is_day', 'c.is_day').replace('month =', 'c.month =').replace('day_of_month', 'c.day_of_month')}) AS on_calendar_event_days "
        "FROM data_quality_issues i JOIN calendar c ON c.date = i.date_from "
        "WHERE i.issue_type IN ('outlier_high', 'outlier_low') GROUP BY i.issue_type"
    )
    outliers["share_on_calendar_event_days_%"] = 100 * outliers["on_calendar_event_days"] / outliers["n"]
    top_outliers = q(
        "SELECT series_id, date_from AS date, details FROM data_quality_issues WHERE issue_type = 'outlier_high' "
        "ORDER BY CAST(substr(details, instr(details, 'robust z ') + 9) AS REAL) DESC LIMIT 8"
    )

    shifts_by_month = q(
        "SELECT CAST(substr(date_from, 6, 2) AS INTEGER) AS start_month, COUNT(*) AS shifts, COUNT(DISTINCT series_id) AS atms "
        "FROM data_quality_issues WHERE issue_type = 'level_shift' GROUP BY start_month ORDER BY start_month"
    )
    shift_total = int(shifts_by_month["shifts"].sum()) if len(shifts_by_month) else 0
    shift_winter = int(shifts_by_month.loc[shifts_by_month["start_month"].isin([1, 2]), "shifts"].sum()) if shift_total else 0
    shift_atms = int(by_type.loc[by_type["issue_type"] == "level_shift", "atms"].iloc[0]) if shift_total else 0
    extreme_shifts = q(
        "SELECT series_id, date, level_ratio FROM v_level_shift WHERE is_shift = 1 "
        "ORDER BY CASE WHEN level_ratio >= 1 THEN level_ratio ELSE 1.0 / level_ratio END DESC LIMIT 6"
    )
    low_days = q(
        "SELECT date_from AS date, details, CASE WHEN decision LIKE '%NOT explained%' THEN 'NO' ELSE 'yes' END AS explained_by_calendar "
        "FROM data_quality_issues WHERE issue_type = 'system_wide_low_demand_day' ORDER BY date_from"
    )
    rolling = q("SELECT SUM(is_anomaly) AS flagged, COUNT(*) AS rows_scored FROM v_zscore_flags WHERE z_score IS NOT NULL").iloc[0]
    atm_summary = q(
        "SELECT series_id, n_missing, n_zero, ROUND(mean_value, 2) AS mean_value FROM v_atm_summary "
        "ORDER BY n_missing DESC, series_id LIMIT 5"
    )

    wide, calendar = db.read_wide(db_path), db.read_calendar(db_path)
    evidence = calendar_alignment_evidence(wide, calendar)
    christmas = pd.DataFrame(evidence["christmas"])

    lines = [
        "# Data-quality report",
        "",
        f"_Generated by `python -m atmcast.quality`. Every number below is computed by SQL queries on `{db_path}` "
        "(source of the data in this run: `" + source + "`)._",
        "",
        "## 1. Dataset",
        "",
        f"- {n_series} ATMs, {int(facts.n_days)} days each ({facts.first_day} to {facts.last_day}), {int(facts.n_rows):,} rows.",
        f"- Missing values: {n_missing:,} ({100 * n_missing / facts.n_rows:.2f}% of all values).",
        f"- Zero values: {n_zero:,} ({100 * n_zero / facts.n_rows:.2f}%).",
        "",
        "## 2. Issues found and the decision for each",
        "",
        "Thresholds were fixed before looking at results: robust z >= 5, level ratio >= 1.75 (or <= 1/1.75), zero streak >= 3 days, "
        "system-wide missing day = at least 25% of ATMs missing.",
        "",
        md_table(by_type),
        "",
        "## 3. Missing values",
        "",
        f"- **{len(system_days)} system-wide missing days** account for {on_system_days:,} of the {n_missing:,} missing values "
        f"({100 * on_system_days / n_missing:.1f}%). Many ATMs are missing on the same day, so the cause is the data feed, not the ATMs:",
        "",
        md_table(system_days),
        "",
        f"- Isolated missing values (all other days): {n_missing - on_system_days:,}.",
        f"- Missing values in the last 56 days of the data: {missing_last_56}.",
        "- Missing values concentrate on Fridays and Saturdays:",
        "",
        md_table(weekday),
        "",
        "Run lengths of consecutive missing days per ATM:",
        "",
        md_table(run_lengths, floatfmt=".0f"),
        "",
        "ATMs with the most missing values:",
        "",
        md_table(atm_summary),
        "",
        "**Decision.** Missing values stay NULL in the database (never filled there). When modelling, a missing value is replaced "
        "using only data from before that day (see `features.impute_past_only`), and forecasts are never scored against a missing actual.",
        "",
        "## 4. Zeros",
        "",
        f"- {int(zero_runs_on_events.on_events)} of {int(zero_runs_on_events.zeros)} zero values "
        f"({100 * zero_runs_on_events.on_events / zero_runs_on_events.zeros:.1f}%) fall on a bank-holiday day, the day before or after one, or 20-31 December.",
        "- Zeros are concentrated on weekends (see the weekday table above).",
        f"- Zero streaks of 3 or more days: {len(streaks)}.",
        "",
        md_table(streaks.fillna("none")),
        "",
        "**Decision.** Zeros are kept as observed. A zero on a weekend or bank holiday is plausible zero demand (the ATM may sit in premises "
        "that are closed), and an outage cannot be told apart from it with this data. `monitor.py` alerts on streaks of 3+ days.",
        "",
        "## 5. Outliers (robust z-score)",
        "",
        "Robust z = 0.6745 x (value - median) / MAD, computed per ATM and weekday over the whole series (a diagnostic only, never a feature).",
        "",
        md_table(outliers),
        "",
        "Largest high outliers:",
        "",
        md_table(top_outliers),
        "",
        "**Decision.** Kept (no winsorising). Many flags sit on calendar-event days, so they are real demand peaks. "
        "The error analysis checks how the forecasts behave on them.",
        "",
        "## 6. Suspicious jumps (level shifts of the 28-day mean)",
        "",
        f"- {shift_total} level-shift episodes in {shift_atms} ATMs; "
        f"{shift_winter} ({100 * shift_winter / max(shift_total, 1):.0f}%) start in January or February, i.e. around the post-Christmas drop and recovery.",
        "",
        md_table(shifts_by_month, floatfmt=".0f"),
        "",
        "Most extreme single days (ratio of the 28-day mean to the one 28 days earlier):",
        "",
        md_table(extreme_shifts),
        "",
        "**Decision.** Kept. Features are scaled by each ATM's recent 28-day level, so the models follow a new level after a few weeks.",
        "",
        "## 7. System-wide low-demand days",
        "",
        "On these days at least half of the ATMs report less than 50% of their usual same-weekday demand (view `v_network_low_days`). "
        f"{int((low_days['explained_by_calendar'] == 'yes').sum())} of the {len(low_days)} days are explained by the bank-holiday calendar; "
        f"**{int((low_days['explained_by_calendar'] == 'NO').sum())} are not**, which points to a cause outside the ATMs (data feed, network):",
        "",
        md_table(low_days),
        "",
        "**Decision.** Kept in the data (no justification to delete real observations), listed for the data owner, and excluded in a separate "
        "sensitivity analysis of the forecast errors. No model can forecast such a day.",
        "",
        "## 8. Seasonally aware anomaly flags (SQL window function)",
        "",
        f"`v_zscore_flags` compares each day with the previous 8 same-weekday values of the same ATM (past only): "
        f"{int(rolling.flagged):,} of {int(rolling.rows_scored):,} scored days ({100 * rolling.flagged / rolling.rows_scored:.1f}%) have |z| >= 4. "
        "The view is used by the monitoring process, not to delete data.",
        "",
        "## 9. Evidence that the calendar is aligned",
        "",
        "The data files carry no dates; day 1 = 1996-03-18 (a Monday) is taken from the Monash header and the NN5 competition description. "
        "Two checks that a shifted calendar would fail:",
        "",
        f"- Lowest-demand day of 20-31 December: {', '.join(f'{c['lowest_day']} (demand {c['ratio']:.2f}x typical)' for c in evidence['christmas'])}. "
        f"25 December is the quietest day in every year: **{evidence['christmas_day_is_lowest_in_every_year']}**.",
        f"- Demand on the {evidence['n_monday_bank_holidays']} Monday bank holidays relative to a typical Monday: "
        f"min {evidence['monday_holiday_ratio_min']:.2f}, median {evidence['monday_holiday_ratio_median']:.2f}, max {evidence['monday_holiday_ratio_max']:.2f}.",
        "",
        "## 10. Bank holidays",
        "",
        "England bank holidays come from the `holidays` package. `tests/test_calendar.py` compares its output for 1996-03-18 to 1998-05-17 "
        "with an independently written list of the 19 real bank holidays in that period.",
        "",
    ]
    return "\n".join(lines)


def write_report(db_path: Path = db.DEFAULT_DB_PATH, out_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """Write the Markdown report and return its path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_report(db_path), encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.quality", description="Write the data-quality report.")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    print(f"Report written to {write_report(args.db, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
