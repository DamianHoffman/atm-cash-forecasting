"""Exploratory data analysis: charts (Matplotlib, Seaborn, Plotly) and the numbers behind them.

Run from the repository root (after ``python -m atmcast.db build``):

    python -m atmcast.eda

Every chart is saved to ``reports/figures``; the numbers quoted in ``docs/eda_findings.md`` are
computed here and stored in ``reports/tables/eda_stats.json``. Effects of the calendar are measured
on *weekday-adjusted* demand: the average ATM demand of a day divided by the median demand of the
same weekday, so that e.g. a Monday bank holiday is compared with a typical Monday.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.colors import ListedColormap
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

from atmcast import db, features

FIG_DIR = Path("reports/figures")
STATS_PATH = Path("reports/tables/eda_stats.json")
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
sns.set_theme(style="whitegrid", context="notebook")


def _save(fig: plt.Figure, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return name


def sample_atms(wide: pd.DataFrame, quantiles: tuple[float, ...]) -> list[str]:
    """ATMs whose mean demand is closest to the given quantiles of all ATM means (deterministic)."""
    means = wide.mean()
    return [str((means - means.quantile(q)).abs().idxmin()) for q in quantiles]


def weekday_adjusted(aggregate: pd.Series) -> pd.Series:
    """Daily aggregate divided by the median of the same weekday."""
    return aggregate / aggregate.groupby(aggregate.index.day_of_week).transform("median")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_sample_series(wide: pd.DataFrame) -> str:
    atms = sample_atms(wide, (0.05, 0.2, 0.4, 0.6, 0.8, 0.95))
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    for ax, atm in zip(axes.ravel(), atms, strict=True):
        series = wide[atm]
        ax.plot(series.index, series, color="0.55", lw=0.8, label="daily withdrawals")
        ax.plot(series.index, series.rolling(28, min_periods=14).mean(), color="C0", lw=2, label="28-day mean")
        missing = series[series.isna()].index
        ax.plot(missing, np.zeros(len(missing)), "|", color="C3", ms=8, label="missing day")
        ax.set_title(f"ATM {atm} (mean {series.mean():.1f})")
        ax.set_ylabel("withdrawals (data units)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Six ATMs of very different size: weekly rhythm, a December peak and scattered missing days", y=1.0)
    fig.tight_layout()
    return _save(fig, "01_sample_atm_series.png")


def fig_scale_distribution(wide: pd.DataFrame) -> dict[str, float]:
    means, cv = wide.mean(), wide.std() / wide.mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(means, bins=20, ax=axes[0], color="C0")
    axes[0].set(title="Average daily withdrawals per ATM", xlabel="mean (data units)", ylabel="number of ATMs")
    sns.histplot(cv, bins=20, ax=axes[1], color="C1")
    axes[1].set(title="Variability per ATM (std / mean)", xlabel="coefficient of variation", ylabel="number of ATMs")
    fig.suptitle("ATMs differ in size, so features must be scaled per ATM", y=1.02)
    fig.tight_layout()
    _save(fig, "02_atm_scale_distribution.png")
    return {
        "atm_mean_min": float(means.min()), "atm_mean_median": float(means.median()), "atm_mean_max": float(means.max()),
        "atm_mean_max_over_min": float(means.max() / means.min()),
        "cv_min": float(cv.min()), "cv_median": float(cv.median()), "cv_max": float(cv.max()),
    }


def fig_weekday_profile(db_path: Path) -> dict[str, object]:
    profile = db.query(db_path, "SELECT series_id, weekday, relative_level FROM v_weekday_profile")
    table = profile.pivot(index="series_id", columns="weekday", values="relative_level")
    table.columns = WEEKDAYS
    table = table.loc[sorted(table.index, key=lambda s: int(s[1:]))]
    order = (table.max(axis=1) / table.min(axis=1)).sort_values().index  # rows sorted by weekly range (peak / lowest day)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    sns.heatmap(table.loc[order], cmap="RdBu_r", center=1.0, vmin=0.3, vmax=1.9, ax=axes[0], yticklabels=False,
                cbar_kws={"label": "demand relative to the ATM's own mean"})
    axes[0].set(title="Weekly profile of every ATM (rows sorted by weekly range)", xlabel="weekday", ylabel="111 ATMs")
    mean_profile = table.mean()
    axes[1].bar(WEEKDAYS, mean_profile, color=["C0"] * 3 + ["C3", "C1"] + ["C0"] * 2)
    axes[1].axhline(1.0, color="k", lw=0.8)
    axes[1].set(title="Average over the ATMs", ylabel="relative demand")
    for i, value in enumerate(mean_profile):
        axes[1].text(i, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    fig.suptitle("Strong weekly seasonality: demand peaks on Thursday and Friday and is lowest on Saturday", y=1.0)
    fig.tight_layout()
    _save(fig, "03_weekday_profile.png")
    spread = (table.max(axis=1) / table.min(axis=1))
    return {
        "mean_profile": {day: float(v) for day, v in mean_profile.items()},
        "peak_day": str(mean_profile.idxmax()), "lowest_day": str(mean_profile.idxmin()),
        "peak_over_lowest": float(mean_profile.max() / mean_profile.min()),
        "atm_peak_day_counts": {day: int(n) for day, n in table.idxmax(axis=1).value_counts().items()},
        "atm_peak_over_lowest_median": float(spread.median()),
    }


def fig_aggregate_trend(wide: pd.DataFrame, calendar: pd.DataFrame) -> dict[str, object]:
    aggregate = (wide / wide.mean()).mean(axis=1)
    holidays = calendar[calendar["is_uk_bank_holiday"] == 1]["date"]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(aggregate.index, aggregate, color="0.65", lw=0.8, label="daily (mean over ATMs, ATM mean = 1)")
    ax.plot(aggregate.index, aggregate.rolling(28, min_periods=14).mean(), color="C0", lw=2.2, label="28-day mean")
    for i, day in enumerate(holidays[holidays.isin(aggregate.index)]):
        ax.axvline(day, color="C3", alpha=0.25, lw=1, label="bank holiday" if i == 0 else None)
    ax.set(title="Total demand over time: no clear trend, a pronounced December peak and a post-Christmas drop",
           xlabel="date", ylabel="relative demand")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _save(fig, "04_aggregate_demand_over_time.png")

    same_window = {}
    for year in sorted(set(aggregate.index.year)):
        window = aggregate[(aggregate.index >= f"{year}-03-18") & (aggregate.index <= f"{year}-05-17")]
        if len(window) == 61:
            same_window[str(year)] = float(window.mean())
    return {"mean_18mar_to_17may_by_year": same_window}


def fig_monthly_and_payday(wide: pd.DataFrame, calendar: pd.DataFrame) -> dict[str, object]:
    aggregate = (wide / wide.mean()).mean(axis=1)
    adjusted = weekday_adjusted(aggregate)
    flags = calendar.set_index("date").loc[aggregate.index]
    monthly = adjusted.groupby([adjusted.index.year, adjusted.index.month]).mean().unstack(0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for year in monthly.columns:
        axes[0].plot(monthly.index, monthly[year], marker="o", label=str(year))
    axes[0].set(title="Weekday-adjusted demand by month", xlabel="month", ylabel="relative to a typical day", xticks=range(1, 13))
    axes[0].legend(title="year")
    # position in the month: 1..15 counted from the start, then -15..-1 counted from the end (-1 = last day)
    position = np.where(flags["day_of_month"] <= 15, flags["day_of_month"], -(flags["days_to_month_end"] + 1))
    labels = list(range(1, 16)) + list(range(-15, 0))
    by_day = adjusted.groupby(position).agg(["mean", "sem"]).reindex(labels)
    in_window = flags["is_payday_window"] == 1
    colours = ["C3" if label in (1, 2, -3, -2, -1) else "C0" for label in labels]
    axes[1].bar(range(len(labels)), by_day["mean"], yerr=1.96 * by_day["sem"], color=colours, capsize=2)
    axes[1].set_xticks(range(len(labels)), [str(label) for label in labels], fontsize=8)
    axes[1].axhline(1.0, color="k", lw=0.8)
    axes[1].set(title="Weekday-adjusted demand by position in the month (red = payday window)", xlabel="day from the start (1..15) | day from the end (-15..-1)", ylabel="relative to a typical day")
    axes[1].set_ylim(0.8, 1.3)
    fig.suptitle("Yearly pattern and month-end effect", y=1.02)
    fig.tight_layout()
    _save(fig, "05_monthly_pattern_and_payday_effect.png")
    inside, outside = adjusted[in_window], adjusted[~in_window]
    return {
        "monthly_mean_by_year": {str(y): {int(m): float(v) for m, v in monthly[y].dropna().items()} for y in monthly.columns},
        "payday_window_mean": float(inside.mean()), "outside_window_mean": float(outside.mean()),
        "payday_window_days": int(len(inside)), "payday_effect_pct": float(100 * (inside.mean() / outside.mean() - 1)),
        "payday_effect_95ci_pct": [float(100 * (inside.mean() - 1.96 * inside.sem()) / outside.mean() - 100),
                                   float(100 * (inside.mean() + 1.96 * inside.sem()) / outside.mean() - 100)],
    }


def fig_holiday_effects(wide: pd.DataFrame, calendar: pd.DataFrame) -> dict[str, object]:
    aggregate = (wide / wide.mean()).mean(axis=1)
    adjusted = weekday_adjusted(aggregate)
    flags = calendar.set_index("date").loc[aggregate.index]
    kind = np.select(
        [flags["is_uk_bank_holiday"] == 1, flags["is_day_before_holiday"] == 1, flags["is_day_after_holiday"] == 1],
        ["bank holiday", "day before", "day after"], default="other day")
    by_kind = adjusted.groupby(kind).agg(["mean", "sem", "count"])
    holidays = flags[flags["is_uk_bank_holiday"] == 1]
    by_name = adjusted.loc[holidays.index].groupby(holidays["holiday_name"]).agg(["mean", "count"]).sort_values("mean")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    order = ["other day", "day before", "bank holiday", "day after"]
    axes[0].bar(order, by_kind.loc[order, "mean"], yerr=1.96 * by_kind.loc[order, "sem"], color=["0.6", "C1", "C3", "C2"], capsize=3)
    axes[0].axhline(1.0, color="k", lw=0.8)
    axes[0].set(title="Around bank holidays (95% interval)", ylabel="weekday-adjusted demand")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].barh([f"{n} (n={int(c)})" for n, c in zip(by_name.index, by_name["count"], strict=True)], by_name["mean"],
                 color=["C3" if v < 1 else "C0" for v in by_name["mean"]])
    axes[1].axvline(1.0, color="k", lw=0.8)
    axes[1].set(title="Bank holidays by name", xlabel="weekday-adjusted demand (1 = a typical day of that weekday)")
    fig.suptitle("Holidays change demand sharply: Christmas Day is almost dead, Monday holidays are busy", y=1.02)
    fig.tight_layout()
    _save(fig, "06_holiday_effects.png")
    return {
        "by_kind": {k: {"mean": float(r["mean"]), "n": int(r["count"])} for k, r in by_kind.iterrows()},
        "by_holiday": {n: {"mean": float(r["mean"]), "n": int(r["count"])} for n, r in by_name.iterrows()},
    }


def fig_stl(panel: features.SeriesPanel) -> dict[str, object]:
    wide = pd.DataFrame(panel.filled, index=panel.dates, columns=list(panel.series_ids))
    atms = sample_atms(wide, (0.1, 0.5, 0.9))
    fig, axes = plt.subplots(4, 3, figsize=(15, 9), sharex="col")
    stats = {}
    for col, atm in enumerate(atms):
        series = wide[atm].dropna().asfreq("D")
        result = STL(series, period=7, robust=True).fit()
        for row, (name, component) in enumerate([("observed", series), ("trend", result.trend), ("weekly seasonal", result.seasonal), ("remainder", result.resid)]):
            axes[row, col].plot(component.index, component, lw=0.9, color=f"C{row}")
            if row == 0:
                axes[row, col].set_title(f"ATM {atm}")
            if col == 0:
                axes[row, col].set_ylabel(name)
        stats[atm] = {
            "weekly_seasonal_share_of_variance": float(result.seasonal.var() / series.var()),
            "trend_share_of_variance": float(result.trend.var() / series.var()),
            "remainder_share_of_variance": float(result.resid.var() / series.var()),
        }
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.suptitle("STL decomposition (period 7, robust): trend + weekly seasonality + remainder for a small, a medium and a large ATM", y=1.0)
    fig.tight_layout()
    _save(fig, "07_stl_decomposition.png")
    return stats


def fig_acf_pacf(panel: features.SeriesPanel) -> dict[str, object]:
    wide = pd.DataFrame(panel.filled, index=panel.dates, columns=list(panel.series_ids))
    atms = sample_atms(wide, (0.1, 0.5, 0.9))
    fig, axes = plt.subplots(2, 3, figsize=(15, 6))
    stats = {}
    for col, atm in enumerate(atms):
        series = wide[atm].dropna()
        plot_acf(series, lags=35, ax=axes[0, col], title=f"ACF, ATM {atm}")
        plot_pacf(series, lags=35, ax=axes[1, col], method="ywm", title=f"PACF, ATM {atm}")
        centred = series - series.mean()
        acf = [float((centred.iloc[lag:].to_numpy() * centred.iloc[: len(centred) - lag].to_numpy()).sum() / (centred**2).sum()) for lag in (1, 7, 14)]
        stats[atm] = {"acf_lag1": acf[0], "acf_lag7": acf[1], "acf_lag14": acf[2]}
    for ax in axes.ravel():
        ax.set_xlabel("lag (days)")
    fig.suptitle("Autocorrelation: spikes at lags 7, 14, 21 ... confirm the weekly cycle (95% bands in blue)", y=1.0)
    fig.tight_layout()
    _save(fig, "08_acf_pacf.png")
    return stats


def fig_missing_zero_map(wide: pd.DataFrame) -> str:
    code = np.where(wide.isna(), 2, np.where(wide == 0, 1, 0)).T
    order = np.argsort(-(code == 2).sum(axis=1))
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.imshow(code[order], aspect="auto", interpolation="nearest", cmap=ListedColormap(["#f2f2f2", "#1f77b4", "#d62728"]))
    ticks = np.linspace(0, len(wide) - 1, 9, dtype=int)
    ax.set_xticks(ticks, [wide.index[i].strftime("%Y-%m") for i in ticks])
    ax.set(title="Where the data are missing (red) or zero (blue): vertical red lines = days when the whole feed was down",
           xlabel="date", ylabel="111 ATMs (most missing values on top)")
    ax.grid(False)
    fig.tight_layout()
    return _save(fig, "09_missing_and_zero_map.png")


def fig_interactive(wide: pd.DataFrame, calendar: pd.DataFrame) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = go.Figure()
    for i, atm in enumerate(wide.columns):
        fig.add_trace(go.Scatter(x=wide.index.strftime("%Y-%m-%d"), y=wide[atm].round(2), mode="lines", name=atm, visible=(i == 0), line={"width": 1.2}))
    buttons = [{"label": atm, "method": "update", "args": [{"visible": [j == i for j in range(len(wide.columns))]}, {"title": f"ATM {atm}: daily withdrawals"}]}
               for i, atm in enumerate(wide.columns)]
    fig.update_layout(title="ATM T1: daily withdrawals", xaxis_title="date", yaxis_title="withdrawals (data units)",
                      updatemenus=[{"buttons": buttons, "direction": "down", "x": 0.01, "y": 1.18, "showactive": True}], height=520)
    fig.write_html(FIG_DIR / "10_interactive_atm_explorer.html", include_plotlyjs="cdn")

    weekly = wide.sum(axis=1, min_count=1).resample("W-SUN").sum(min_count=1)
    holidays = calendar[calendar["is_uk_bank_holiday"] == 1]
    fig2 = go.Figure(go.Scatter(x=weekly.index, y=weekly, mode="lines+markers", name="weekly total"))
    for day, name in zip(holidays["date"], holidays["holiday_name"], strict=True):
        if weekly.index[0] <= day <= weekly.index[-1]:
            fig2.add_vline(x=day, line_width=1, line_dash="dot", line_color="crimson", annotation_text=name, annotation_textangle=-90, annotation_font_size=9)
    fig2.update_layout(title="Weekly total withdrawals of all ATMs with bank holidays (weeks with missing days look lower)", xaxis_title="week ending", yaxis_title="total withdrawals", height=480)
    fig2.write_html(FIG_DIR / "11_interactive_weekly_total.html", include_plotlyjs="cdn")
    return ["10_interactive_atm_explorer.html", "11_interactive_weekly_total.html"]


FINDINGS_PATH = Path("docs/eda_findings.md")


def write_findings(stats: dict[str, object], path: Path = FINDINGS_PATH) -> Path:
    """Write docs/eda_findings.md. Every number is taken from ``stats`` (computed in this module)."""
    stats = json.loads(json.dumps(stats))  # same types as when the file is read back (JSON object keys are strings)
    sc, wd, tr = stats["scale"], stats["weekday"], stats["trend"]["mean_18mar_to_17may_by_year"]
    mp, hol, stl, acf = stats["month_and_payday"], stats["holidays"], stats["stl"], stats["acf"]
    monthly = mp["monthly_mean_by_year"]
    years = sorted(tr)
    stl_share = [v["weekly_seasonal_share_of_variance"] for v in stl.values()]
    trend_share = [v["trend_share_of_variance"] for v in stl.values()]
    acf7 = [v["acf_lag7"] for v in acf.values()]
    acf1 = [v["acf_lag1"] for v in acf.values()]
    names = hol["by_holiday"]
    new_year = names["New Year's Day"]["mean"]
    lines = [
        "# Exploratory data analysis: findings",
        "",
        "_Generated by `python -m atmcast.eda`; every number comes from code. Charts are in `reports/figures`. "
        "Calendar effects are measured on weekday-adjusted demand (a day's average ATM demand divided by the median of the same weekday)._",
        "",
        "## What the data look like",
        "",
        f"1. **ATMs differ a lot in size.** Mean daily withdrawals range from {sc['atm_mean_min']:.1f} to {sc['atm_mean_max']:.1f} "
        f"(median {sc['atm_mean_median']:.1f}; largest / smallest = {sc['atm_mean_max_over_min']:.1f}x); the coefficient of variation is {sc['cv_min']:.2f}-{sc['cv_max']:.2f} "
        f"(median {sc['cv_median']:.2f}). *Consequence:* one model for all ATMs needs features scaled per ATM, and errors must be compared with scale-free metrics (WAPE, MASE). "
        "(`01_sample_atm_series.png`, `02_atm_scale_distribution.png`)",
        f"2. **Weekly seasonality dominates.** Relative to the ATM's own mean, demand is {wd['mean_profile']['Thu']:.2f} on Thursday and {wd['mean_profile']['Fri']:.2f} on Friday, "
        f"but {wd['mean_profile']['Sat']:.2f} on Saturday (peak / lowest = {wd['peak_over_lowest']:.1f}). {wd['atm_peak_day_counts'].get('Thu', 0)} ATMs peak on Thursday and "
        f"{wd['atm_peak_day_counts'].get('Fri', 0)} on Friday. In an STL decomposition of three ATMs the weekly component carries {100 * min(stl_share):.0f}-{100 * max(stl_share):.0f}% of the variance, "
        f"the trend only {100 * min(trend_share):.0f}-{100 * max(trend_share):.0f}%. The autocorrelation at lag 7 is {min(acf7):.2f}-{max(acf7):.2f} against {min(acf1):.2f}-{max(acf1):.2f} at lag 1. "
        "*Consequence:* the same weekday of earlier weeks is the strongest predictor, which is why the baselines and the features are built on it. "
        "(`03_weekday_profile.png`, `07_stl_decomposition.png`, `08_acf_pacf.png`)",
        f"3. **Yearly pattern and trend.** Demand peaks in December ({monthly[years[0]]['12']:.2f} in {years[0]}, {monthly[years[1]]['12']:.2f} in {years[1]}) and drops in January "
        f"({monthly[years[1]]['1']:.2f} in {years[1]}, {monthly['1998']['1']:.2f} in 1998). Comparing the same window (18 March to 17 May) in three years gives "
        f"{tr[years[0]]:.3f}, {tr[years[1]]:.3f} and {tr[years[2]]:.3f}: demand drifts up by about {100 * (tr[years[2]] / tr[years[0]]) ** 0.5 - 100:.0f}% per year. "
        "With only 2.2 years of data, a yearly cycle and a trend cannot be separated reliably, and a December peak has only two examples. "
        "(`04_aggregate_demand_over_time.png`, `05_monthly_pattern_and_payday_effect.png`)",
        f"4. **Payday window.** Demand in the last 3 and first 2 days of a month is {mp['payday_effect_pct']:.1f}% higher than on other days "
        f"(95% interval {mp['payday_effect_95ci_pct'][0]:.1f}% to {mp['payday_effect_95ci_pct'][1]:.1f}%, {mp['payday_window_days']} days in the window). "
        "The window was defined in advance, not tuned on the data. (`05_monthly_pattern_and_payday_effect.png`)",
        f"5. **Bank holidays matter a lot, in both directions.** Christmas Day is the quietest day ({names['Christmas Day']['mean']:.2f}x a typical day), then Boxing Day ({names['Boxing Day']['mean']:.2f}) "
        f"and New Year's Day ({new_year:.2f}); Monday holidays are busy: Easter Monday {names['Easter Monday']['mean']:.2f}, Spring bank holiday "
        f"{names['Spring Bank Holiday']['mean']:.2f}, Late summer bank holiday {names['Late Summer Bank Holiday']['mean']:.2f}, May Day {names['May Day']['mean']:.2f}. "
        f"The day before a holiday averages {hol['by_kind']['day before']['mean']:.2f} (n = {hol['by_kind']['day before']['n']}). Every holiday has only 2-3 examples, so holiday effects are "
        "learnable only roughly. (`06_holiday_effects.png`, `11_interactive_weekly_total.html`)",
        "6. **Missing days and zeros are structured, not random.** Whole-feed outages and weekend zeros are described in `reports/data_quality_report.md`. (`09_missing_and_zero_map.png`)",
        "",
        "## Charts",
        "",
        "| File | What it shows |",
        "|---|---|",
        "| `01_sample_atm_series.png` | six ATMs from small to large, 28-day mean, missing days |",
        "| `02_atm_scale_distribution.png` | spread of ATM size and variability |",
        "| `03_weekday_profile.png` | weekly profile of every ATM and the average |",
        "| `04_aggregate_demand_over_time.png` | total demand, 28-day mean, bank holidays |",
        "| `05_monthly_pattern_and_payday_effect.png` | monthly pattern by year; month-end effect |",
        "| `06_holiday_effects.png` | demand around and on bank holidays |",
        "| `07_stl_decomposition.png` | trend / weekly seasonality / remainder for 3 ATMs |",
        "| `08_acf_pacf.png` | autocorrelation and partial autocorrelation for 3 ATMs |",
        "| `09_missing_and_zero_map.png` | missing values and zeros for all ATMs and days |",
        "| `10_interactive_atm_explorer.html` | Plotly: pick any ATM from a dropdown |",
        "| `11_interactive_weekly_total.html` | Plotly: weekly total demand with bank holidays |",
        "",
        "## Implications for the models",
        "",
        "- Scale every ATM by its recent level (trailing 28-day mean) and use the same-weekday history as the main input.",
        "- Give the models the calendar of the target day (weekday, payday window, bank-holiday flags, day before/after), because these effects are large and known in advance.",
        "- Expect the biggest errors around holidays, where there are very few training examples; the error analysis tests this.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_all(db_path: Path = db.DEFAULT_DB_PATH) -> dict[str, object]:
    """Create every chart and return (and store) the numbers behind them."""
    wide, calendar = db.read_wide(db_path), db.read_calendar(db_path)
    panel = features.make_panel(wide, calendar)
    stats: dict[str, object] = {}
    stats["sample_series"] = fig_sample_series(wide)
    stats["scale"] = fig_scale_distribution(wide)
    stats["weekday"] = fig_weekday_profile(db_path)
    stats["trend"] = fig_aggregate_trend(wide, calendar)
    stats["month_and_payday"] = fig_monthly_and_payday(wide, calendar)
    stats["holidays"] = fig_holiday_effects(wide, calendar)
    stats["stl"] = fig_stl(panel)
    stats["acf"] = fig_acf_pacf(panel)
    stats["missing_map"] = fig_missing_zero_map(wide)
    stats["interactive"] = fig_interactive(wide, calendar)
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_findings(stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.eda", description="Create the EDA charts.")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB_PATH)
    args = parser.parse_args(argv)
    run_all(args.db)
    print(f"Charts written to {FIG_DIR}; numbers in {STATS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
