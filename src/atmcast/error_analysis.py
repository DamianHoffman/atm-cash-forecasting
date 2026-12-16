"""Error analysis: where, when and why do the forecasts miss?

Everything is computed from ``reports/tables/forecasts.csv.gz`` (all final models, all 16 evaluation
windows) joined with the calendar and the data-quality findings in the database:

    python -m atmcast.error_analysis

Outputs: tables in ``reports/tables/error_*.csv``, charts ``reports/figures/13-18_*.png`` and the
report ``docs/error_analysis.md``. Verdicts on hypotheses follow rules written down in the code
(see ``hypotheses``), so a sentence cannot contradict the numbers.

Definitions: error = forecast - actual (positive = too much cash). WAPE = sum|error| / sum(actual).
The "best model" is the one with the lowest development WAPE (horizons 1-14), as decided before the
hold-out was used.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from atmcast import db, evaluate

TABLES_DIR = Path("reports/tables")
FIG_DIR = Path("reports/figures")
DOC_PATH = Path("docs/error_analysis.md")
BASELINE = "mean_same_weekday_4w"
SEASONAL = "seasonal_naive_7"
EVENT_ORDER = ["bank holiday", "day before holiday", "day after holiday", "Christmas period (20-31 Dec)", "payday window", "ordinary day"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
sns.set_theme(style="whitegrid", context="notebook")


@dataclass
class Inputs:
    """Scored forecasts (one row per forecast with a known actual) plus context."""

    scored: pd.DataFrame
    best_model: str
    unexplained_days: list[pd.Timestamp]
    level_shift_atms: set[str]
    atm_mean: pd.Series
    missing_28: pd.DataFrame  # fold x series_id -> number of missing days in the 28 days before the origin
    shift_winter_share: float  # share of level-shift episodes that start in January or February


def wape(frame: pd.DataFrame) -> float:
    return float(100 * frame["abs_error"].sum() / frame["y_true"].sum())


def bias(frame: pd.DataFrame) -> float:
    return float(100 * frame["error"].sum() / frame["y_true"].sum())


def load_inputs(db_path: Path = db.DEFAULT_DB_PATH, tables_dir: Path = TABLES_DIR) -> Inputs:
    """Read forecasts and join calendar, ATM level and data-quality findings."""
    forecasts = pd.read_csv(tables_dir / "forecasts.csv.gz", parse_dates=["origin_date", "target_date"])
    calendar = db.read_calendar(db_path).rename(columns={"date": "target_date"})
    keep = ["target_date", "weekday", "weekday_name", "is_uk_bank_holiday", "holiday_name", "is_day_before_holiday",
            "is_day_after_holiday", "is_payday_window", "month", "day_of_month"]
    scored = forecasts.merge(calendar[keep], on="target_date", how="left", validate="many_to_one")
    scored = scored.dropna(subset=["y_true", "y_pred"]).copy()
    atm_mean = db.query(db_path, "SELECT series_id, mean_value FROM v_atm_summary").set_index("series_id")["mean_value"]
    scored["error"] = scored["y_pred"] - scored["y_true"]
    scored["abs_error"] = scored["error"].abs()
    scored["atm_mean"] = scored["series_id"].map(atm_mean)
    scored["rel_error"] = scored["abs_error"] / scored["atm_mean"]
    christmas = (scored["month"] == 12) & (scored["day_of_month"] >= 20)
    scored["event"] = np.select(
        [scored["is_uk_bank_holiday"] == 1, scored["is_day_before_holiday"] == 1, scored["is_day_after_holiday"] == 1,
         christmas, scored["is_payday_window"] == 1],
        EVENT_ORDER[:-1], default=EVENT_ORDER[-1])

    results_dev = pd.read_csv(tables_dir / "results_dev.csv")
    dev14 = results_dev[results_dev["horizon_days"] == "1-14"]
    best = str(dev14.loc[dev14["WAPE_%"].idxmin(), "model"])
    unexplained = db.query(db_path, "SELECT date_from FROM data_quality_issues WHERE issue_type = 'system_wide_low_demand_day' "
                                    "AND decision LIKE '%NOT explained%'")["date_from"]
    shifts = db.query(db_path, "SELECT DISTINCT series_id FROM data_quality_issues WHERE issue_type = 'level_shift'")["series_id"]

    panel = evaluate.load_panel(db_path)
    origin_index = panel.dates.get_indexer(sorted(scored["origin_date"].unique()))
    origin_dates = panel.dates[origin_index]
    folds = scored.drop_duplicates("origin_date").set_index("origin_date")["fold"]
    missing = pd.DataFrame(np.round(panel.missing_frac28[origin_index] * 28), index=origin_dates, columns=list(panel.series_ids))
    missing.index = [folds[d] for d in origin_dates]
    starts = db.query(db_path, "SELECT CAST(substr(date_from, 6, 2) AS INTEGER) AS m FROM data_quality_issues WHERE issue_type = 'level_shift'")["m"]
    return Inputs(scored, best, [pd.Timestamp(d) for d in unexplained], set(shifts), atm_mean, missing, float(starts.isin([1, 2]).mean()))


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def summary_by(scored: pd.DataFrame, by: str | list[str], models: list[str]) -> pd.DataFrame:
    """n, WAPE and bias for each group and model."""
    rows = []
    for model in models:
        part = scored[scored["model"] == model]
        for key, group in part.groupby(by, observed=True):
            rows.append({"model": model, **(dict(zip(by, key, strict=True)) if isinstance(by, list) else {by: key}),
                         "n": len(group), "WAPE_%": wape(group), "bias_%": bias(group)})
    return pd.DataFrame(rows)


def bootstrap_improvement(scored: pd.DataFrame, model: str, baseline: str, split: str | None, by: str,
                          n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Relative WAPE reduction of ``model`` versus ``baseline`` with a 95% bootstrap interval.

    ``by`` is the unit that is resampled: ``series_id`` (ATMs) or ``fold`` (14-day windows).
    """
    sub = scored[scored["model"].isin([model, baseline])]
    if split:
        sub = sub[sub["split"] == split]
    keys = ["fold", "horizon", "series_id"]
    errors = sub.pivot_table(index=keys, columns="model", values="abs_error").dropna()
    actual = sub[sub["model"] == model].set_index(keys)["y_true"].reindex(errors.index)
    unit = errors.index.get_level_values(by)
    sums = pd.DataFrame({"a": errors[model].to_numpy(), "b": errors[baseline].to_numpy(), "y": actual.to_numpy()}).groupby(unit.to_numpy()).sum()
    a, b, y = sums["a"].to_numpy(), sums["b"].to_numpy(), sums["y"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
    draws = 1 - (a[idx].sum(axis=1) / y[idx].sum(axis=1)) / (b[idx].sum(axis=1) / y[idx].sum(axis=1))
    return {"improvement_%": float(100 * (1 - a.sum() / b.sum())), "ci_low_%": float(100 * np.percentile(draws, 2.5)), "ci_high_%": float(100 * np.percentile(draws, 97.5))}


def bootstrap_table(inputs: Inputs) -> pd.DataFrame:
    rows = []
    for split in ("dev", "holdout"):
        for baseline in (SEASONAL, BASELINE, "ets_holt_winters", "ridge_direct"):
            if baseline == inputs.best_model:
                continue
            for by, label in (("series_id", "resampling ATMs"), ("fold", "resampling 14-day windows")):
                rows.append({"split": split, "versus": baseline, "interval_by": label,
                             **bootstrap_improvement(inputs.scored, inputs.best_model, baseline, split, by)})
    return pd.DataFrame(rows)


def window_table(inputs: Inputs, models: list[str]) -> pd.DataFrame:
    """WAPE of each model in each of the 16 windows (plus first dates and whether a calendar event is inside)."""
    rows = []
    for fold, group in inputs.scored[inputs.scored["model"] == inputs.best_model].groupby("fold"):
        row = {"fold": fold, "split": group["split"].iloc[0], "from": group["target_date"].min().date().isoformat(),
               "to": group["target_date"].max().date().isoformat(),
               "bank_holidays": int(group.drop_duplicates("target_date")["is_uk_bank_holiday"].sum()),
               "unexplained_low_days": int(group["target_date"].isin(inputs.unexplained_days).any())}
        for model in models:
            row[model] = wape(inputs.scored[(inputs.scored["model"] == model) & (inputs.scored["fold"] == fold)])
        rows.append(row)
    return pd.DataFrame(rows)


def weekday_week_table(inputs: Inputs, models: list[str]) -> pd.DataFrame:
    """WAPE for the same weekday in the first and in the second week of the window (separates horizon from weekday)."""
    scored = inputs.scored.assign(week=np.where(inputs.scored["horizon"] <= 7, "week 1 (days 1-7)", "week 2 (days 8-14)"))
    return summary_by(scored[scored["model"].isin(models)], ["split", "weekday_name", "week"], models)


def worst_forecasts(inputs: Inputs, n: int = 20) -> pd.DataFrame:
    """The n forecasts of the best model with the largest error relative to the ATM's average demand."""
    best = inputs.scored[inputs.scored["model"] == inputs.best_model]
    baseline = inputs.scored[inputs.scored["model"] == BASELINE].set_index(["fold", "horizon", "series_id"])["y_pred"]
    top = best.sort_values("rel_error", ascending=False).head(n).copy()
    top["baseline_forecast"] = [baseline.get((f, h, s), np.nan) for f, h, s in zip(top["fold"], top["horizon"], top["series_id"], strict=True)]
    top["context"] = np.select(
        [top["target_date"].isin(inputs.unexplained_days), top["is_uk_bank_holiday"] == 1,
         (top["is_day_before_holiday"] == 1) | (top["is_day_after_holiday"] == 1), (top["month"] == 12) & (top["day_of_month"] >= 20),
         top["y_true"] == 0],
        ["network-wide low day (no calendar reason)", "bank holiday", "day before/after bank holiday", "Christmas period", "zero demand"],
        default="ordinary day")
    cols = ["split", "series_id", "target_date", "weekday_name", "horizon", "y_true", "y_pred", "baseline_forecast", "error", "rel_error", "context"]
    top = top[cols].rename(columns={"y_true": "actual", "y_pred": "forecast", "baseline_forecast": "mean4_forecast", "rel_error": "error_in_ATM_means"})
    top["target_date"] = top["target_date"].dt.date.astype(str)
    return top.reset_index(drop=True)


def residual_diagnostics(inputs: Inputs) -> dict[str, object]:
    """Distribution, autocorrelation and common (network-wide) component of the best model's residuals."""
    best = inputs.scored[inputs.scored["model"] == inputs.best_model]
    scaled = (best["y_true"] - best["y_pred"]) / best["atm_mean"]
    daily = best.assign(resid=scaled).pivot_table(index="target_date", columns="series_id", values="resid").sort_index()
    lags = list(range(1, 15))
    acf = [float(np.nanmean([daily[col].autocorr(lag) for col in daily.columns])) for lag in lags]
    corr = daily.corr().to_numpy()
    mean_pairwise = float(np.nanmean(corr[~np.eye(len(corr), dtype=bool)]))
    date_effect = daily.mean(axis=1)
    share_date = float(date_effect.var() / (daily.stack().var() + 1e-12))
    return {
        "n": int(len(scaled)), "mean": float(scaled.mean()), "std": float(scaled.std()), "median": float(scaled.median()),
        "skew": float(stats.skew(scaled)), "excess_kurtosis": float(stats.kurtosis(scaled)),
        "share_abs_above_1": float((scaled.abs() > 1).mean()), "acf_lags": lags, "acf": acf,
        "mean_pairwise_correlation": mean_pairwise, "date_effect_share_of_variance": share_date, "scaled": scaled.to_numpy(),
    }


def hypotheses(inputs: Inputs) -> tuple[pd.DataFrame, dict[str, object]]:
    """Root-cause hypotheses with a test and a verdict rule fixed in the code."""
    s, best = inputs.scored, inputs.scored[inputs.scored["model"] == inputs.best_model]
    total_error = best["abs_error"].sum()
    extra: dict[str, object] = {}
    rows = []

    event = best[best["event"].isin(EVENT_ORDER[:4])]
    share_rows, share_error = len(event) / len(best), event["abs_error"].sum() / total_error
    ratio = share_error / share_rows
    extra["event_share_rows"], extra["event_share_error"] = share_rows, share_error
    rows.append({"id": "H1", "hypothesis": "Calendar events (bank holiday, day before/after, 20-31 Dec) carry more error than ordinary days",
                 "test": "share of absolute error / share of forecasts on those days; supported if the ratio >= 1.5",
                 "result": f"{100 * share_error:.1f}% of the error on {100 * share_rows:.1f}% of the forecasts (ratio {ratio:.2f})",
                 "verdict": "supported" if ratio >= 1.5 else "not supported"})

    odd = best[best["target_date"].isin(inputs.unexplained_days)]
    rest = best.drop(odd.index)
    share_odd = odd["abs_error"].sum() / total_error
    share_days = len(odd) / len(best)
    extra["odd_days"], extra["odd_share_error"], extra["wape_without_odd"] = [d.date().isoformat() for d in inputs.unexplained_days], share_odd, wape(rest)
    rows.append({"id": "H2", "hypothesis": "A few network-wide abnormal days (no calendar reason) account for a large part of the error",
                 "test": "share of absolute error on the days flagged 'system_wide_low_demand_day' and not explained by the calendar; supported if > 3x their share of days",
                 "result": f"{len(inputs.unexplained_days)} days = {100 * share_days:.1f}% of the forecasts but {100 * share_odd:.1f}% of the error; WAPE {wape(best):.2f}% -> {wape(rest):.2f}% without them",
                 "verdict": "supported" if share_odd > 3 * share_days else "not supported"})

    per_atm = best.groupby("series_id").agg(err=("abs_error", "sum"), vol=("y_true", "sum")).sort_values("err", ascending=False)
    top = per_atm.head(max(1, round(0.1 * len(per_atm))))
    conc = (top["err"].sum() / per_atm["err"].sum()) / (top["vol"].sum() / per_atm["vol"].sum())
    extra["top_atm_error_share"], extra["top_atm_volume_share"] = top["err"].sum() / per_atm["err"].sum(), top["vol"].sum() / per_atm["vol"].sum()
    rows.append({"id": "H3", "hypothesis": "Errors concentrate in a few ATMs",
                 "test": "the 10% of ATMs with the largest error: share of error / share of withdrawals; supported if >= 1.5",
                 "result": f"top {len(top)} ATMs: {100 * extra['top_atm_error_share']:.1f}% of the error on {100 * extra['top_atm_volume_share']:.1f}% of the volume (ratio {conc:.2f})",
                 "verdict": "supported" if conc >= 1.5 else "not supported"})

    zero = best[best["y_true"] == 0]
    share_zero_rows, share_zero_err = len(zero) / len(best), zero["abs_error"].sum() / total_error
    extra["zero_forecast_vs_mean"] = float((zero["y_pred"] / zero["atm_mean"]).mean()) if len(zero) else float("nan")
    rows.append({"id": "H4", "hypothesis": "Days with zero demand (mostly weekend zeros) are over-forecast and hurt accuracy",
                 "test": "share of absolute error / share of forecasts on days whose actual is 0; supported if ratio >= 2",
                 "result": f"{len(zero)} zero days = {100 * share_zero_rows:.2f}% of the forecasts, {100 * share_zero_err:.2f}% of the error (ratio {share_zero_err / max(share_zero_rows, 1e-12):.2f})",
                 "verdict": "supported" if share_zero_err / max(share_zero_rows, 1e-12) >= 2 else "not supported"})

    groups = best.groupby(["fold", "series_id"]).agg(err=("abs_error", "sum"), vol=("y_true", "sum")).reset_index()
    groups["missing_days_28"] = [inputs.missing_28.at[f, s] for f, s in zip(groups["fold"], groups["series_id"], strict=True)]
    groups["bin"] = pd.cut(groups["missing_days_28"], [-1, 0, 2, 28], labels=["0 missing", "1-2 missing", "3+ missing"])
    by_bin = groups.groupby("bin", observed=True).agg(err=("err", "sum"), vol=("vol", "sum"), n=("err", "size"))
    by_bin["wape"] = 100 * by_bin["err"] / by_bin["vol"]
    extra["missing_bins"] = by_bin.reset_index()[["bin", "n", "wape"]].astype({"bin": str})
    low, high = by_bin["wape"].iloc[0], by_bin["wape"].iloc[-1]
    rows.append({"id": "H5", "hypothesis": "Missing days in the 28 days before the forecast origin (imputed values) make forecasts worse",
                 "test": "WAPE of (window, ATM) groups with 3+ missing days vs 0 missing days; supported if >= 1.2x",
                 "result": " | ".join(f"{b}: {w:.1f}% (n={n})" for b, w, n in zip(by_bin.index, by_bin["wape"], by_bin["n"], strict=True)),
                 "verdict": "supported" if high / low >= 1.2 else "not supported"})

    shifted = best[best["series_id"].isin(inputs.level_shift_atms)]
    other = best[~best["series_id"].isin(inputs.level_shift_atms)]
    rows.append({"id": "H6", "hypothesis": "ATMs with level shifts in the data-quality check are harder to forecast",
                 "test": "WAPE of the flagged ATMs vs the others; supported if >= 1.1x",
                 "result": (f"{len(inputs.level_shift_atms)} flagged ATMs: {wape(shifted):.2f}% vs others {wape(other):.2f}% (all windows); hold-out only: "
                            f"{wape(shifted[shifted['split'] == 'holdout']):.2f}% vs {wape(other[other['split'] == 'holdout']):.2f}%. "
                            f"{100 * inputs.shift_winter_share:.0f}% of the flagged episodes start in January or February, so the flag mostly marks ATMs with strong post-Christmas swings, not one-off structural breaks. "
                            + ("The gap persists in the hold-out, which has no festive season, so these ATMs are also harder to forecast in ordinary weeks."
                               if wape(shifted[shifted["split"] == "holdout"]) / wape(other[other["split"] == "holdout"]) >= 1.1
                               else "The gap disappears in the hold-out, so it is a festive-season effect.")),
                 "verdict": "supported" if wape(shifted) / wape(other) >= 1.1 else "not supported"})

    wk = best.assign(week=np.where(best["horizon"] <= 7, 1, 2))
    parts = []
    for split in ("dev", "holdout"):
        g = wk[wk["split"] == split].groupby("week").apply(wape, include_groups=False)
        parts.append(f"{split}: week 1 {g[1]:.2f}% -> week 2 {g[2]:.2f}%")
    dev_g = wk[wk["split"] == "dev"].groupby("week").apply(wape, include_groups=False)
    hold_g = wk[wk["split"] == "holdout"].groupby("week").apply(wape, include_groups=False)
    rise_dev, rise_hold = dev_g[2] > dev_g[1], hold_g[2] > hold_g[1]
    clean = wk[(wk["split"] == "holdout") & ~wk["target_date"].isin(inputs.unexplained_days)].groupby("week").apply(wape, include_groups=False)
    parts.append(f"hold-out without the unexplained day(s): week 1 {clean[1]:.2f}% -> week 2 {clean[2]:.2f}%")
    rows.append({"id": "H7", "hypothesis": "Error grows with the forecast horizon (week 2 is worse than week 1)",
                 "test": "WAPE of days 8-14 vs days 1-7 (windows start on Monday, so both weeks hold the same weekdays); supported if higher in both splits",
                 "result": "; ".join(parts),
                 "verdict": "supported" if rise_dev and rise_hold else ("mixed" if rise_dev or rise_hold else "not supported")})

    by_day = best.groupby("weekday_name").apply(wape, include_groups=False).reindex(WEEKDAYS)
    rows.append({"id": "H8", "hypothesis": "Accuracy depends strongly on the weekday",
                 "test": "highest / lowest WAPE across weekdays; supported if >= 1.3",
                 "result": f"lowest {by_day.min():.1f}% ({by_day.idxmin()}), highest {by_day.max():.1f}% ({by_day.idxmax()})",
                 "verdict": "supported" if by_day.max() / by_day.min() >= 1.3 else "not supported"})
    return pd.DataFrame(rows), extra


def season_table(inputs: Inputs) -> pd.DataFrame:
    """WAPE by period: development festive season (15 Dec - 31 Jan), other development days, hold-out."""
    s = inputs.scored
    festive = ((s["month"] == 12) & (s["day_of_month"] >= 15)) | (s["month"] == 1)
    period = np.where(s["split"] == "holdout", "hold-out",
                      np.where(festive, "development: festive season (15 Dec - 31 Jan)", "development: other days"))
    models = [m for m in ["naive", SEASONAL, BASELINE, "ets_holt_winters", "ridge_direct", inputs.best_model] if m in set(s["model"])]
    rows = []
    for label in ("development: festive season (15 Dec - 31 Jan)", "development: other days", "hold-out"):
        part = s[period == label]
        row = {"period": label, "days": int(part["target_date"].nunique())}
        row.update({m: wape(part[part["model"] == m]) for m in models})
        row["gain_vs_mean4_%"] = 100 * (1 - row[inputs.best_model] / row[BASELINE])
        row["gain_vs_ets_%"] = 100 * (1 - row[inputs.best_model] / row["ets_holt_winters"])
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_table(inputs: Inputs) -> pd.DataFrame:
    """Results with all days and without the unexplained network-wide days, for every model and split."""
    out = []
    for label, frame in (("all days", inputs.scored), ("without unexplained network-wide low days", inputs.scored[~inputs.scored["target_date"].isin(inputs.unexplained_days)])):
        for split in ("dev", "holdout"):
            part = frame[frame["split"] == split]
            for model, group in part.groupby("model"):
                out.append({"days": label, "split": split, "model": model, "WAPE_%": wape(group)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_all(inputs: Inputs, resid: dict[str, object], worst: pd.DataFrame) -> None:
    s, best = inputs.scored, inputs.best_model
    models = [m for m in ["naive", SEASONAL, BASELINE, "ets_holt_winters", "ridge_direct", "hgb_direct"] if m in set(s["model"])]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, split in zip(axes, ("dev", "holdout"), strict=True):
        for m in models:
            if m == "naive":
                continue
            g = s[(s["model"] == m) & (s["split"] == split)].groupby("horizon").apply(wape, include_groups=False)
            ax.plot(g.index, g.values, marker="o", lw=2.6 if m == best else 1.2, label=m)
        ax.set(title=f"WAPE by forecast day ({split} windows)", xlabel="days ahead (1 = Monday, ..., 7 = Sunday, 8 = Monday ...)", ylabel="WAPE, %")
    axes[0].legend(fontsize=8)
    fig.suptitle("Error by horizon day: the pattern follows the weekday (windows start on Monday), not only the horizon", y=1.02)
    fig.tight_layout(); _save(fig, "13_error_by_horizon.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for m in (best, BASELINE, SEASONAL):
        g = s[s["model"] == m].groupby("weekday_name").apply(wape, include_groups=False).reindex(WEEKDAYS)
        axes[0].plot([d[:3] for d in WEEKDAYS], g.values, marker="o", label=m, lw=2.6 if m == best else 1.4)
    axes[0].set(title="WAPE by weekday of the target day (all windows)", ylabel="WAPE, %"); axes[0].legend(fontsize=8)
    width = 0.27
    for i, m in enumerate((best, BASELINE, SEASONAL)):
        g = s[s["model"] == m].groupby("event").apply(wape, include_groups=False).reindex(EVENT_ORDER)
        axes[1].bar(np.arange(len(EVENT_ORDER)) + (i - 1) * width, g.values, width, label=m)
    axes[1].set_xticks(range(len(EVENT_ORDER)), [e.replace(" (", "\n(") for e in EVENT_ORDER], fontsize=8)
    axes[1].set(title="WAPE by calendar event (all windows)", ylabel="WAPE, %")
    fig.tight_layout(); _save(fig, "14_error_by_weekday_and_event.png")

    per_atm = s.groupby(["model", "series_id"]).apply(wape, include_groups=False).rename("WAPE_%").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (label, frame) in zip(axes, (("all windows", s), ("hold-out only", s[s["split"] == "holdout"])), strict=True):
        data = frame.groupby(["model", "series_id"]).apply(wape, include_groups=False).rename("WAPE_%").reset_index()
        sns.boxplot(data=data, y="model", x="WAPE_%", order=models, ax=ax, color="C0", fliersize=2)
        ax.set(title=f"Distribution of WAPE over the 111 ATMs ({label})", xlabel="WAPE of one ATM, %", ylabel="")
    fig.tight_layout(); _save(fig, "15_per_atm_error_distribution.png")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    scaled = resid["scaled"]
    sns.histplot(np.clip(scaled, -2, 2), bins=60, ax=axes[0, 0], color="C0")
    axes[0, 0].set(title="Residuals in units of the ATM's mean demand (clipped to +-2)", xlabel="(actual - forecast) / ATM mean")
    stats.probplot(scaled, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Normal QQ-plot of the residuals (heavy tails = departures at the ends)")
    axes[1, 0].bar(resid["acf_lags"], resid["acf"], color="C1")
    axes[1, 0].axhline(0, color="k", lw=0.8)
    axes[1, 0].set(title="Average autocorrelation of an ATM's daily residuals", xlabel="lag (days)", ylabel="autocorrelation")
    b = s[s["model"] == best]
    axes[1, 1].scatter(b["y_pred"] / b["atm_mean"], b["error"] / b["atm_mean"], s=3, alpha=0.25)
    axes[1, 1].axhline(0, color="k", lw=0.8)
    axes[1, 1].set(title="Error vs forecast (both in ATM means): spread grows with the level", xlabel="forecast / ATM mean", ylabel="(forecast - actual) / ATM mean", ylim=(-3, 3))
    fig.suptitle(f"Residual diagnostics of {best}", y=1.0)
    fig.tight_layout(); _save(fig, "16_residual_diagnostics.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, (_, row) in zip(axes.ravel(), worst.head(6).iterrows(), strict=False):
        sub = s[(s["model"] == best) & (s["series_id"] == row["series_id"])].sort_values("target_date")
        centre = pd.Timestamp(row["target_date"])
        window = sub[(sub["target_date"] >= centre - pd.Timedelta(days=10)) & (sub["target_date"] <= centre + pd.Timedelta(days=10))]
        ax.plot(window["target_date"], window["y_true"], "o-", color="0.3", label="actual")
        ax.plot(window["target_date"], window["y_pred"], "s--", color="C3", label=best)
        ax.axvline(centre, color="C1", alpha=0.4)
        ax.set_title(f"{row['series_id']} {row['target_date']} ({row['context']})", fontsize=8.5)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("The six worst forecasts (by error relative to the ATM's average demand), +-10 days around the date", y=1.0)
    fig.tight_layout(); _save(fig, "17_worst_forecasts.png")

    # Average over the ATMs that have an actual on that day, each ATM divided by its own mean, so that days with
    # fewer reporting ATMs (feed outages) do not look like a collapse of demand.
    relative = s[s["model"].isin([best, BASELINE])].assign(y_true=lambda d: d["y_true"] / d["atm_mean"], y_pred=lambda d: d["y_pred"] / d["atm_mean"])
    daily = relative.groupby(["model", "target_date"])[["y_true", "y_pred"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(15, 5))
    actual = daily[daily["model"] == best].set_index("target_date")["y_true"]
    ax.plot(actual.index, actual, color="0.2", lw=1.4, label="actual")
    for m, colour in ((best, "C3"), (BASELINE, "C0")):
        f = daily[daily["model"] == m].set_index("target_date")["y_pred"]
        ax.plot(f.index, f, lw=1.1, color=colour, label=m)
    first_holdout = s.loc[s["split"] == "holdout", "target_date"].min()
    ax.axvspan(first_holdout, actual.index.max(), color="C2", alpha=0.08, label="hold-out")
    for d in inputs.unexplained_days:
        ax.axvline(d, color="C1", lw=2, alpha=0.7)
        ax.annotate("no calendar\nreason", (d, 0.15), fontsize=8, color="C1", ha="center")
    for d in s.loc[s["is_uk_bank_holiday"] == 1, "target_date"].unique():
        ax.axvline(d, color="C4", lw=0.8, alpha=0.4, ls=":")
    ax.set(title="Average demand per ATM and day (ATM mean = 1): actual vs forecast, dotted lines = bank holidays", xlabel="date", ylabel="relative demand")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); _save(fig, "18_network_total_actual_vs_forecast.png")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md(frame: pd.DataFrame, fmt: str = ".2f") -> str:
    return frame.to_markdown(index=False, floatfmt=fmt)


def build_report(inputs: Inputs, tables: dict[str, pd.DataFrame], resid: dict[str, object], extra: dict[str, object]) -> str:
    s, best = inputs.scored, inputs.best_model
    res_dev, res_hold = (pd.read_csv(TABLES_DIR / f"results_{k}.csv") for k in ("dev", "holdout"))

    def get(res: pd.DataFrame, model: str, group: str, col: str) -> float:
        return float(res[(res["model"] == model) & (res["horizon_days"] == group)][col].iloc[0])

    def gain(res: pd.DataFrame, baseline: str, group: str, col: str) -> float:
        return 100 * (1 - get(res, best, group, col) / get(res, baseline, group, col))

    boot, win, worst, hyp = tables["bootstrap"], tables["windows"], tables["worst"], tables["hypotheses"]
    sens = tables["sensitivity"].pivot_table(index=["split", "model"], columns="days", values="WAPE_%").reset_index()
    context_counts = worst["context"].value_counts()
    odd = ", ".join(extra["odd_days"])
    event_tab = summary_by(s, "event", [best, BASELINE]).pivot(index="event", columns="model", values="WAPE_%").reindex(EVENT_ORDER).reset_index()
    event_tab.insert(1, "share_of_forecasts_%", [100 * (s[s["model"] == best]["event"] == e).mean() for e in EVENT_ORDER])
    atm = tables["per_atm"]
    atm_best = atm[atm["model"] == best]["WAPE_%"]
    r = resid
    holdout_wins = int((win[win["split"] == "holdout"][best] < win[win["split"] == "holdout"][BASELINE]).sum())
    all_wins = int((win[best] < win[BASELINE]).sum())
    season = tables["season"].set_index("period")
    g_fest, g_other, g_hold = (season.loc[k, "gain_vs_mean4_%"] for k in ("development: festive season (15 Dec - 31 Jan)", "development: other days", "hold-out"))
    festive_text = (f"Gain over {BASELINE}: {g_fest:.1f}% in the festive season of the development period, {g_other:.1f}% on the other development days, {g_hold:.1f}% on the hold-out. "
                    + ("Most of the development-period advantage therefore comes from the festive season, where the simple baselines cannot follow the pre-Christmas peak and the January drop; "
                       "outside it the advantage is moderate. " if g_fest > 1.5 * g_other else "The advantage is spread fairly evenly over the periods. ")
                    + "The hold-out is short (4 windows) and contains one unexplained abnormal day, which hits every model.")
    shift_h = win[(win["bank_holidays"] > 0) | (win["unexplained_low_days"] > 0)]
    quiet = win[(win["bank_holidays"] == 0) & (win["unexplained_low_days"] == 0)]
    gap_events = float(100 * (1 - shift_h[best].mean() / shift_h[BASELINE].mean()))
    gap_quiet = float(100 * (1 - quiet[best].mean() / quiet[BASELINE].mean()))

    lines = [
        "# Error analysis",
        "",
        f"_Generated by `python -m atmcast.error_analysis`. Best model = **{best}** (lowest development WAPE over days 1-14, chosen before the hold-out was used). "
        "Error = forecast - actual; WAPE = sum|error| / sum(actual). Every number is computed by code from `reports/tables/forecasts.csv.gz`._",
        "",
        "## 1. Headline",
        "",
        f"- **Development windows (12, selection period):** {best} WAPE {get(res_dev, best, '1-14', 'WAPE_%'):.2f}% / MASE {get(res_dev, best, '1-14', 'MASE'):.3f}; "
        f"{gain(res_dev, SEASONAL, '1-14', 'WAPE_%'):.1f}% lower WAPE than {SEASONAL}, {gain(res_dev, BASELINE, '1-14', 'WAPE_%'):.1f}% lower than {BASELINE}.",
        f"- **Hold-out (4 windows, 56 days, used once):** WAPE {get(res_hold, best, '1-14', 'WAPE_%'):.2f}% / MASE {get(res_hold, best, '1-14', 'MASE'):.3f}; "
        f"{gain(res_hold, SEASONAL, '1-14', 'WAPE_%'):.1f}% lower WAPE than {SEASONAL}, {gain(res_hold, BASELINE, '1-14', 'WAPE_%'):.1f}% lower than {BASELINE}.",
        f"- {festive_text}",
        "",
        "## 2. How certain are the comparisons?",
        "",
        f"Relative WAPE reduction of {best} versus each competitor, with 95% bootstrap intervals (2000 resamples). Resampling ATMs asks 'would other ATMs behave the same?'; "
        "resampling 14-day windows asks 'would other weeks behave the same?' and is the more honest of the two here, because the windows share network-wide shocks.",
        "",
        md(boot),
        "",
        "### 2.1 Where does the advantage come from?",
        "",
        md(tables["season"].assign(days=lambda d: d["days"].astype(int).astype(str)), ".1f"),
        "",
        f"{best} has a lower WAPE than {BASELINE} in {all_wins} of the {win['fold'].nunique()} windows ({holdout_wins} of the 4 hold-out windows). "
        f"In windows containing a bank holiday or an unexplained low day the average WAPE is {gap_events:.1f}% lower than the baseline's; in windows without any it is {gap_quiet:.1f}% lower.",
        "",
        md(win[["fold", "split", "from", "to", "bank_holidays", "unexplained_low_days", best, BASELINE, "ets_holt_winters", SEASONAL]], ".1f"),
        "",
        "## 3. Where the error comes from",
        "",
        "### 3.1 Horizon and weekday",
        "",
        "![error by horizon](../reports/figures/13_error_by_horizon.png)",
        "",
        "Every window starts on a Monday, so horizon day 1 is always a Monday and day 7 a Sunday: the curve above is confounded with the weekday. "
        "To separate the two, compare the same weekday in week 1 and in week 2 (hypothesis H7 below).",
        "",
        "### 3.2 Weekday and calendar events",
        "",
        "![error by weekday and event](../reports/figures/14_error_by_weekday_and_event.png)",
        "",
        md(event_tab, ".1f"),
        "",
        "### 3.3 Worst 20 forecasts",
        "",
        f"The 20 forecasts of {best} with the largest error relative to the ATM's average demand (`error_in_ATM_means` = |error| / ATM mean). Context of the 20: "
        + ", ".join(f"{n} x {c}" for c, n in context_counts.items()) + ".",
        "",
        md(worst, ".2f"),
        "",
        "![worst forecasts](../reports/figures/17_worst_forecasts.png)",
        "",
        "### 3.4 Network level",
        "",
        "![network total](../reports/figures/18_network_total_actual_vs_forecast.png)",
        "",
        f"Days flagged by the data-quality check as network-wide low demand without any calendar reason: {odd}. On such days the forecast is far above the actual for almost every ATM at once; "
        "see the sensitivity table below.",
        "",
        "### 3.5 ATMs",
        "",
        "![per-ATM distribution](../reports/figures/15_per_atm_error_distribution.png)",
        "",
        f"Per-ATM WAPE of {best} (all windows): min {atm_best.min():.1f}%, median {atm_best.median():.1f}%, max {atm_best.max():.1f}%. "
        f"Spearman correlation of per-ATM WAPE with the ATM's mean demand: {tables['atm_corr']['with_mean']:.2f}; with its coefficient of variation: {tables['atm_corr']['with_cv']:.2f}.",
        "",
        "## 4. Residual diagnostics",
        "",
        "![residuals](../reports/figures/16_residual_diagnostics.png)",
        "",
        f"- Residual = (actual - forecast) / ATM mean demand. Mean {r['mean']:+.3f}, median {r['median']:+.3f}, standard deviation {r['std']:.3f}, skewness {r['skew']:.2f}, excess kurtosis {r['excess_kurtosis']:.1f}: "
        f"{'heavy-tailed' if r['excess_kurtosis'] > 1 else 'light-tailed'} and {'right-skewed (actual above forecast)' if r['skew'] > 0.5 else ('left-skewed' if r['skew'] < -0.5 else 'roughly symmetric')}. "
        f"{100 * r['share_abs_above_1']:.1f}% of the residuals exceed one ATM-mean in size.",
        f"- Autocorrelation of an ATM's daily residuals: lag 1 = {r['acf'][0]:.2f}, lag 7 = {r['acf'][6]:.2f}, lag 14 = {r['acf'][13]:.2f}. "
        + ("Residuals are not white noise: some structure is left." if max(abs(x) for x in r["acf"]) > 0.2 else "No strong leftover structure (all |autocorrelation| <= 0.2)."),
        f"- Different ATMs make the same mistake on the same day: the mean correlation between two ATMs' residuals is {r['mean_pairwise_correlation']:.2f} and the average residual of a date explains "
        f"{100 * r['date_effect_share_of_variance']:.0f}% of the residual variance. Network-wide events (holidays, abnormal days) are therefore a main source of error.",
        "",
        "## 5. Hypotheses about root causes",
        "",
        "Each hypothesis has a test and a verdict rule fixed in the code (`error_analysis.hypotheses`). These are descriptive checks with fixed thresholds, not formal significance tests; "
        "with 16 windows and eight hypotheses they should be read as leads to follow up, not as proven causes.",
        "",
        md(hyp[["id", "hypothesis", "test", "result", "verdict"]]),
        "",
        "### Sensitivity: the days without a calendar explanation",
        "",
        f"WAPE (days 1-14) of every model with all days and without {odd}. The ranking of the models is "
        + ("unchanged" if tables["ranking_same"] else "changed") + " when these days are excluded.",
        "",
        md(sens),
        "",
        "## 6. Next steps",
        "",
        "1. **Treat network-wide abnormal days as a data question, not a modelling one.** Ask the data owner what happened on the unexplained days. In production, the monitoring step (`monitor.py`) should flag such a day and keep it out of the 28-day error average.",
        "2. **Give the model better holiday information.** Add 'days to next bank holiday', the position of the day in a long weekend and the Christmas-to-New-Year period explicitly. Each holiday appears only 2-3 times in the data, so a simple, strongly regularised treatment is needed.",
        "3. **Widen the boosting grid** to 63-127 leaves (see `docs/overfitting_analysis.md`) and re-tune on the development windows only.",
        "4. **Quantify uncertainty for cash planning**: use the empirical error quantiles per horizon (used in the cash simulation) instead of a single point forecast.",
        "5. **Evaluate on more windows.** Four hold-out windows give wide intervals; an evaluation with weekly origins and a longer history would narrow them.",
        "",
    ]
    return "\n".join(lines)


def run(db_path: Path = db.DEFAULT_DB_PATH, tables_dir: Path = TABLES_DIR) -> Path:
    """Compute all tables, charts and the report."""
    inputs = load_inputs(db_path, tables_dir)
    models = sorted(inputs.scored["model"].unique())
    tables: dict[str, pd.DataFrame] = {}
    tables["bootstrap"] = bootstrap_table(inputs)
    tables["windows"] = window_table(inputs, models)
    tables["worst"] = worst_forecasts(inputs)
    tables["hypotheses"], extra = hypotheses(inputs)
    tables["sensitivity"] = sensitivity_table(inputs)
    tables["season"] = season_table(inputs)
    tables["event"] = summary_by(inputs.scored, "event", [m for m in models if m != "naive"])
    per_atm = inputs.scored.groupby(["model", "series_id"]).apply(wape, include_groups=False).rename("WAPE_%").reset_index()
    tables["per_atm"] = per_atm
    best_atm = per_atm[per_atm["model"] == inputs.best_model].set_index("series_id")["WAPE_%"]
    atm_stats = inputs.scored[inputs.scored["model"] == inputs.best_model].groupby("series_id")["y_true"].agg(["mean", "std"])
    tables["atm_corr"] = {"with_mean": float(stats.spearmanr(best_atm, atm_stats["mean"].reindex(best_atm.index))[0]),
                          "with_cv": float(stats.spearmanr(best_atm, (atm_stats["std"] / atm_stats["mean"]).reindex(best_atm.index))[0])}
    sens = tables["sensitivity"]
    rank = lambda days: tuple(sens[(sens["days"] == days) & (sens["split"] == "holdout")].sort_values("WAPE_%")["model"])  # noqa: E731
    tables["ranking_same"] = rank("all days") == rank("without unexplained network-wide low days")
    resid = residual_diagnostics(inputs)

    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(tables_dir / f"error_{name}.csv", index=False)
    plot_all(inputs, resid, tables["worst"])
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(build_report(inputs, tables, resid, extra), encoding="utf-8")
    return DOC_PATH


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.error_analysis", description="Error analysis report.")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB_PATH)
    args = parser.parse_args(argv)
    print(f"Report written to {run(args.db)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
