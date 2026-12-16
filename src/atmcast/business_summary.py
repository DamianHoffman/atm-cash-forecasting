"""Business summary (about 1.5 pages, plain language) for Cash Management, built from computed facts.

    python -m atmcast.business_summary
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from atmcast.facts import BASELINE, DISPLAY_NAMES, MODEL_ORDER, SEASONAL, TABLES_DIR, collect_facts

OUTPUT_PATH = Path("reports/business_summary.md")


def build(tables_dir: Path = TABLES_DIR) -> str:
    f = collect_facts(tables_dir=tables_dir)
    best, hold = f["models"]["best"], f["models"]["holdout"]
    d, v = f["data"], f["validation"]
    row = lambda m, g: hold[(hold["model"] == m) & (hold["horizon_days"] == g)].iloc[0]  # noqa: E731
    impr, idle, cash = f["improvement"]["holdout"]["1-14"], f["cash"]["idle_at_5"], f["cash"]["headline"]
    boot = f["bootstrap"]
    ci = boot[(boot["split"] == "holdout") & (boot["versus"] == BASELINE) & (boot["interval_by"] == "resampling 14-day windows")].iloc[0]
    season = f["season"]
    ev = f["events"][f["events"]["model"] == best].set_index("event")["WAPE_%"]
    sens = f["sensitivity"]
    s_all = float(sens[(sens["model"] == best) & (sens["split"] == "holdout") & (sens["days"] == "all days")]["WAPE_%"].iloc[0])
    s_clean = float(sens[(sens["model"] == best) & (sens["split"] == "holdout") & (sens["days"] != "all days")]["WAPE_%"].iloc[0])
    per_atm = pd.read_csv(tables_dir / "error_per_atm.csv")
    atm = per_atm[per_atm["model"] == best]["WAPE_%"]
    buf = cash[(cash["model"] == best) & (cash["buffer_quantile"] == 0.95)].iloc[0]
    table = pd.DataFrame(
        [{"Model": DISPLAY_NAMES[m], "Error, days 1-7": f"{row(m, '1-7')['WAPE_%']:.1f}%", "Error, days 1-14": f"{row(m, '1-14')['WAPE_%']:.1f}%",
          "Too high (+) / too low (-)": f"{row(m, '1-14')['bias_%']:+.1f}%"} for m in MODEL_ORDER if m != "naive"]
    )
    lines = [
        "# ATM cash demand forecast: summary for Cash Management",
        "",
        "## What we forecast",
        "",
        f"For each of {d['n_series']} ATMs we forecast the cash withdrawn on each of the next 14 days (and report the first 7 days separately), using the previous days' withdrawals and the calendar "
        f"(weekday, month end, bank holidays). The data are public NN5 competition data from UK ATMs ({d['first_day']} to {d['last_day']}, {d['n_days']} days per ATM). They are old, so weekday and payday patterns "
        "may differ today; treat the numbers as a demonstration of the method, not as a promise for your network.",
        "",
        "## How good is it?",
        "",
        f"We tested on the last 8 weeks ({v['spans']['holdout'][0]} to {v['spans']['holdout'][1]}), which were not used to choose anything. "
        f"Error is measured as WAPE: the total size of the forecast mistakes divided by the total cash withdrawn (lower is better).",
        "",
        table.to_markdown(index=False),
        "",
        f"- The best model, **{DISPLAY_NAMES[best].lower()}**, is wrong by **{row(best, '1-14')['WAPE_%']:.1f}%** of withdrawals on average over the two weeks, "
        f"**{impr['seasonal']['WAPE']:.0f}% less** than repeating last week's value and {impr['mean4']['WAPE']:.1f}% less than the 4-week average (95% range {ci['ci_low_%']:.1f}% to {ci['ci_high_%']:.1f}%, from the four test windows).",
        f"- The advantage over the 4-week average is large around Christmas ({season.loc['development: festive season (15 Dec - 31 Jan)', 'gain_vs_mean4_%']:.0f}% in the festive season of the earlier test period) "
        f"and modest on ordinary days ({season.loc['development: other days', 'gain_vs_mean4_%']:.0f}%). The 4-week average is a strong rule and should stay in use as a fallback.",
        f"- Individual ATMs differ: the error of {DISPLAY_NAMES[best].lower()} ranges from {atm.min():.0f}% to {atm.max():.0f}% across ATMs (median {atm.median():.0f}%).",
        f"- The first-week error on the test period ({row(best, '1-7')['WAPE_%']:.1f}%) is higher than the two-week error ({row(best, '1-14')['WAPE_%']:.1f}%), the opposite of what one expects. "
        "The most likely reason is that the first weeks of the test windows contain Easter week and one abnormal day (see below); with only four windows this cannot be proven.",
        "",
        "## What it means for cash",
        "",
        f"We simulated one cash delivery per ATM per week: cash = forecast + a safety buffer taken from past forecast errors. To keep stock-outs at 5% of ATM-weeks, the {DISPLAY_NAMES[best].lower()} forecast needs "
        f"**{idle[best]:.1f}%** of demand as idle cash, against {idle[SEASONAL]:.1f}% for \"same weekday last week\" and {idle[BASELINE]:.1f}% for the 4-week average: "
        f"**{100 * (1 - idle[best] / idle[SEASONAL]):.0f}% less idle cash** than the first rule. With a 95% buffer the extra cash is about +{buf['buffer_week_A_%']:.0f}% of the forecast for the first week "
        f"and +{buf['buffer_week_B_%']:.0f}% for the second. (Simplifications: weekly independent refills, no delivery lead time, observed withdrawals treated as demand; details in `docs/cash_simulation.md`.)",
        "",
        "## Where it fails",
        "",
        f"- **Bank holidays.** Error is {ev['bank holiday']:.0f}% on bank holidays and {ev['day before holiday']:.0f}% on the day before one, against {ev['ordinary day']:.0f}% on ordinary days. "
        f"On Christmas Day 1997 the forecast was {f['christmas_day_forecast_over_actual']:.1f} times the actual demand; each holiday appears only 2-3 times in the data.",
        f"- **Abnormal days.** On {len(d['unexplained_low_days'])} days ({', '.join(d['unexplained_low_days'])}) almost every ATM withdrew far less than usual and no holiday explains it. No model can forecast this; "
        f"without these days the test error would be {s_clean:.1f}% instead of {s_all:.1f}%. The cause should be checked with the data owner.",
        f"- **Data gaps.** {d['n_missing']:,} values ({d['pct_missing']:.1f}%) are missing, {d['missing_on_system_days']:,} of them on {d['n_system_missing_days']} days when the whole data feed failed. "
        "Missing values are filled only from earlier days, never from later ones.",
        "- **Short test.** The final test has only 4 two-week windows, so small differences between the better models (for example gradient boosting vs Holt-Winters) are uncertain.",
        "",
        "## Recommendation",
        "",
        f"1. Use the {DISPLAY_NAMES[best].lower()} forecast plus a buffer from past errors for weekly cash orders; keep the 4-week average as fallback and cross-check.",
        "2. Review bank-holiday weeks (Christmas, Easter and the surrounding days) by hand.",
        "3. Run the monitoring report each week: it compares the model with the baseline over the last 28 days and checks for missing days, zero streaks and extreme values.",
        "4. Ask the data owner about the abnormal days, and re-run this evaluation on current data from your own network before changing any process.",
        "",
        "_All numbers in this document are produced by code from `reports/tables`; see `results_summary.md` and the technical README for method and limitations._",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.business_summary", description="Write the business summary.")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(), encoding="utf-8")
    print(f"Business summary written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
