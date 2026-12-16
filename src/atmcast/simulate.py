"""Cash-planning simulation: weekly replenishment, cash = forecast sum + safety buffer.

Question: if an ATM is refilled once a week with *forecast demand + a buffer*, how often does it run
out of cash (stock-out) and how much cash is left unused (idle cash)? Better forecasts should need a
smaller buffer for the same service level.

Method (no leakage):

1. The 14-day forecast of each window is cut into week A (days 1-7) and week B (days 8-14).
2. For every model the relative weekly error (actual - forecast) / forecast of all ATMs in the
   DEVELOPMENT windows is collected, separately for week A and week B.
3. The buffer is a quantile of those past errors (e.g. the 90th or 95th percentile). It is applied
   to the HOLD-OUT windows, which the calibration never saw: cash = forecast x (1 + buffer).
4. Stock-out = the ATM-week's actual demand exceeds the cash; idle cash = cash left over.

Assumptions (also in docs/cash_simulation.md): one delivery per week at the start of the week, no
intra-week top-up and no lead time; observed withdrawals stand for demand (real demand may be higher
if an ATM ran dry); every week is independent (leftover cash is not carried over); weeks with a
missing actual day are skipped; week B uses forecasts made 8-14 days ahead.

    python -m atmcast.simulate
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TABLES_DIR = Path("reports/tables")
FIGURE_PATH = Path("reports/figures/19_cash_tradeoff.png")
DOC_PATH = Path("docs/cash_simulation.md")
HEADLINE_QUANTILES = (0.90, 0.95)
CURVE_QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99)
WEEKS = ("A (days 1-7)", "B (days 8-14)")


def weekly_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per model, window, ATM and week: forecast sum and actual sum (complete weeks only)."""
    frame = forecasts.assign(week=np.where(forecasts["horizon"] <= 7, WEEKS[0], WEEKS[1]))
    grouped = frame.groupby(["model", "split", "fold", "series_id", "week"]).agg(
        forecast=("y_pred", "sum"), actual=("y_true", "sum"), n=("y_pred", "size"), n_actual=("y_true", "count")
    ).reset_index()
    weekly = grouped[(grouped["n"] == 7) & (grouped["n_actual"] == 7) & (grouped["forecast"] > 0)].drop(columns=["n", "n_actual"])
    return weekly.assign(relative_error=(weekly["actual"] - weekly["forecast"]) / weekly["forecast"])


def buffer_fractions(weekly: pd.DataFrame, model: str, quantile: float) -> dict[str, float]:
    """Buffer (as a fraction of the forecast) for each week type: the given quantile of DEVELOPMENT errors, never negative."""
    dev = weekly[(weekly["model"] == model) & (weekly["split"] == "dev")]
    return {week: max(float(dev.loc[dev["week"] == week, "relative_error"].quantile(quantile)), 0.0) for week in WEEKS}


def simulate(weekly: pd.DataFrame, models: list[str], quantiles: tuple[float, ...]) -> pd.DataFrame:
    """Apply the buffers to the hold-out and measure stock-outs and idle cash for every model and quantile."""
    rows = []
    for model in models:
        for q in quantiles:
            buffers = buffer_fractions(weekly, model, q)
            result = {"model": model, "buffer_quantile": q, "buffer_week_A_%": 100 * buffers[WEEKS[0]], "buffer_week_B_%": 100 * buffers[WEEKS[1]]}
            for split in ("dev", "holdout"):
                part = weekly[(weekly["model"] == model) & (weekly["split"] == split)]
                cash = part["forecast"] * (1 + part["week"].map(buffers))
                short = (part["actual"] - cash).clip(lower=0)
                idle = (cash - part["actual"]).clip(lower=0)
                prefix = "" if split == "holdout" else "dev_"
                result[f"{prefix}stock_out_rate_%"] = float(100 * (part["actual"] > cash).mean())
                if split == "holdout":
                    result.update({
                        "atm_weeks": len(part),
                        "unserved_demand_%": float(100 * short.sum() / part["actual"].sum()),
                        "idle_cash_%_of_demand": float(100 * idle.sum() / part["actual"].sum()),
                        "average_idle_cash_units": float(idle.mean()),
                        "cash_loaded_vs_demand": float(cash.sum() / part["actual"].sum()),
                    })
            rows.append(result)
    return pd.DataFrame(rows)


def idle_at_stock_out(curve: pd.DataFrame, target_pct: float) -> float:
    """Idle cash (% of demand) a model needs to reach a given hold-out stock-out frequency (linear interpolation along its buffer curve)."""
    ordered = curve.sort_values("stock_out_rate_%")
    x, y = ordered["stock_out_rate_%"].to_numpy(), ordered["idle_cash_%_of_demand"].to_numpy()
    if not (x.min() <= target_pct <= x.max()):
        return float("nan")
    return float(np.interp(target_pct, x, y))


def plot(curves: pd.DataFrame, path: Path = FIGURE_PATH) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9, 6))
    for model, part in curves.groupby("model"):
        part = part.sort_values("buffer_quantile")
        ax.plot(part["stock_out_rate_%"], part["idle_cash_%_of_demand"], marker="o", ms=4, label=model)
    ax.set(title="Cash trade-off on the hold-out: stock-outs vs idle cash (each point = one buffer quantile, 50% ... 99%)",
           xlabel="ATM-weeks with a stock-out, %", ylabel="idle cash, % of demand")
    ax.set_title(ax.get_title(), fontsize=10)
    ax.legend(fontsize=8, title="curves further down-left are better")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def write_doc(headline: pd.DataFrame, curves: pd.DataFrame, path: Path = DOC_PATH) -> Path:
    """docs/cash_simulation.md: assumptions, results and computed take-aways."""
    models = list(curves["model"].unique())
    targets = (5.0, 10.0)
    interp = pd.DataFrame({f"idle cash at {t:g}% stock-outs (% of demand)": {m: idle_at_stock_out(curves[curves["model"] == m], t) for m in models} for t in targets}).reset_index(names="model")
    best_col = interp.columns[1]
    best = interp.sort_values(best_col).iloc[0]
    worst = interp.sort_values(best_col).dropna().iloc[-1]
    reference = interp[interp["model"] == "seasonal_naive_7"].iloc[0][best_col]
    show = headline[["model", "buffer_quantile", "buffer_week_A_%", "buffer_week_B_%", "dev_stock_out_rate_%", "stock_out_rate_%", "unserved_demand_%", "idle_cash_%_of_demand", "average_idle_cash_units", "cash_loaded_vs_demand"]]
    lines = [
        "# Cash-planning simulation",
        "",
        "_Generated by `python -m atmcast.simulate`; every number is computed from the forecasts in `reports/tables/forecasts.csv.gz`._",
        "",
        "**Question.** If an ATM is refilled once a week with *forecast demand + a safety buffer*, how often does it run out of cash and how much cash stays idle? "
        "A more accurate forecast should need a smaller buffer for the same service level.",
        "",
        "## Method",
        "",
        "1. Each 14-day forecast is cut into week A (days 1-7) and week B (days 8-14); the weekly forecast is the sum of the 7 daily forecasts.",
        "2. For each model, the relative weekly errors `(actual - forecast) / forecast` of all ATMs in the 12 *development* windows are collected, separately for week A and week B.",
        "3. The buffer is the 90th (or 95th) percentile of those past errors (never below 0). It is then applied to the 4 *hold-out* windows, which the calibration never saw: `cash = forecast x (1 + buffer)`.",
        "4. A **stock-out** is an ATM-week whose actual demand exceeds the cash; **idle cash** is what is left over; **unserved demand** is the part of the demand above the cash.",
        "",
        "## Assumptions and limits",
        "",
        "- One delivery per week at the start of the week; no intra-week top-up, no delivery lead time, no cost of a visit.",
        "- Observed withdrawals stand for demand; real demand could be higher where an ATM actually ran dry (withdrawals are censored).",
        "- Every ATM-week is independent: leftover cash is not carried into the next week (this overstates the cash a planner would need).",
        "- ATM-weeks with a missing actual day are skipped. Week B uses forecasts made 8-14 days earlier.",
        "- The hold-out has only 4 windows (8 ATM-weeks per ATM) and contains one abnormal day, so rates are noisy. Amounts are in the data's own units (the currency is not stated in the data).",
        "",
        "## Results on the hold-out (buffers calibrated on the development windows)",
        "",
        "`dev_stock_out_rate_%` is the stock-out rate on the calibration windows themselves (it should be close to 100 - quantile); the hold-out rate in the next column shows how well the buffer carried over.",
        "",
        show.to_markdown(index=False, floatfmt=".2f"),
        "",
        "## Fair comparison: idle cash at the same service level",
        "",
        "Stock-out rates differ between models for the same quantile, so the table above is not a like-for-like comparison. "
        "The chart plots, for every model, stock-outs against idle cash over buffer quantiles from 50% to 99%; the table below reads the curves at fixed stock-out rates "
        "(linear interpolation; empty = outside the range the model reaches).",
        "",
        "![cash trade-off](../reports/figures/19_cash_tradeoff.png)",
        "",
        interp.to_markdown(index=False, floatfmt=".1f"),
        "",
        f"At {targets[0]:g}% stock-outs the cheapest model is **{best['model']}** with {best[best_col]:.1f}% idle cash"
        + (f", against {reference:.1f}% for the seasonal naive forecast ({100 * (1 - best[best_col] / reference):.0f}% less)." if np.isfinite(reference) else ".")
        + f" The most expensive model that reaches this rate is {worst['model']} with {worst[best_col]:.1f}%.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(tables_dir: Path = TABLES_DIR) -> dict[str, pd.DataFrame]:
    """Run the simulation from the stored forecasts and write tables, chart and document."""
    forecasts = pd.read_csv(tables_dir / "forecasts.csv.gz", parse_dates=["origin_date", "target_date"])
    weekly = weekly_table(forecasts)
    models = [m for m in ["naive", "seasonal_naive_7", "mean_same_weekday_4w", "ets_holt_winters", "ridge_direct", "hgb_direct"] if m in set(weekly["model"])]
    curves = simulate(weekly, models, CURVE_QUANTILES)
    headline = curves[curves["buffer_quantile"].isin(HEADLINE_QUANTILES)].sort_values(["buffer_quantile", "idle_cash_%_of_demand"]).reset_index(drop=True)
    curves.to_csv(tables_dir / "cash_simulation_curves.csv", index=False)
    headline.to_csv(tables_dir / "cash_simulation.csv", index=False)
    plot(curves)
    write_doc(headline, curves)
    return {"headline": headline, "curves": curves}


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    argparse.ArgumentParser(prog="python -m atmcast.simulate", description="Cash-planning simulation.").parse_args(argv)
    run()
    print(f"Simulation written to {DOC_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
