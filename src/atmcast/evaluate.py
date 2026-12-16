"""The experiment: tune on the development folds, then evaluate the chosen models on the hold-out.

Steps (each one can be repeated; finished work is cached in ``reports/cache``):

    python -m atmcast.evaluate tune       # candidates on the 12 development folds, choose the winners
    python -m atmcast.evaluate holdout    # baselines + winners on every fold (the hold-out is first used here)
    python -m atmcast.evaluate collect    # write forecasts and result tables to reports/tables
    python -m atmcast.evaluate smoke      # tiny run on 8 ATMs (used by CI)

Add ``--budget SECONDS`` to stop starting new tasks after that time (useful for limited runners).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import db, features, metrics, models, validation

TABLES_DIR = Path("reports/tables")
STRIDE = 2  # every 2nd origin day is used as a training row (neighbouring days are near-duplicates)

FIXED_BASELINES: dict[str, Callable[[], models.Forecaster]] = {
    "naive": models.Naive,
    "seasonal_naive_7": models.SeasonalNaive,
    "mean_same_weekday_4w": models.MeanSameWeekday,
}

# Candidates per model family. The grids are small and regularised on purpose; they were fixed in advance.
FAMILIES: dict[str, dict[str, Callable[[], models.Forecaster]]] = {
    "ets_holt_winters": {
        "ets_no_trend": lambda: models.HoltWinters("ets_no_trend", None),
        "ets_damped_trend": lambda: models.HoltWinters("ets_damped_trend", True),
    },
    "ridge_direct": {
        f"ridge_alpha_{alpha:g}": (lambda a=alpha: models.GlobalDirect(f"ridge_alpha_{a:g}", models.make_ridge(a), STRIDE))
        for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)  # 1e4 and 1e5 added after the best alpha sat at the edge of the first grid (development folds only)
    },
    "hgb_direct": {
        "hgb_leaves7_iter100": lambda: models.GlobalDirect(
            "hgb_leaves7_iter100", models.make_hgb(max_leaf_nodes=7, max_iter=100), STRIDE),
        "hgb_leaves15_iter100": lambda: models.GlobalDirect(
            "hgb_leaves15_iter100", models.make_hgb(max_leaf_nodes=15, max_iter=100), STRIDE),
        "hgb_leaves31_iter200": lambda: models.GlobalDirect(
            "hgb_leaves31_iter200", models.make_hgb(max_leaf_nodes=31, max_iter=200), STRIDE),
        "hgb_leaves15_iter100_abs": lambda: models.GlobalDirect(
            "hgb_leaves15_iter100_abs", models.make_hgb(max_leaf_nodes=15, max_iter=100, loss="absolute_error"), STRIDE),
    },
}
ALL_CANDIDATES = {name: make for family in FAMILIES.values() for name, make in family.items()}


def load_panel(db_path: Path = db.DEFAULT_DB_PATH, n_series: int | None = None) -> features.SeriesPanel:
    """Build the panel from the database (the single source of truth for the data)."""
    wide, calendar = db.read_wide(db_path), db.read_calendar(db_path)
    if n_series is not None:
        wide = wide.iloc[:, :n_series]
    return features.make_panel(wide, calendar)


def tune_all(panel: features.SeriesPanel, cache_dir: Path, tables_dir: Path, budget: float | None) -> dict[str, str] | None:
    """Run every candidate on the development folds; return {family: winner} once all are finished."""
    folds = validation.make_folds(panel.n_days)
    missing, _ = validation.tune(panel, ALL_CANDIDATES, folds, cache_dir, budget)
    if missing:
        print(f"{missing} development tasks still to run.")
        return None
    results = validation.collect(cache_dir, list(ALL_CANDIDATES))
    dev = results[results["split"] == validation.DEV]
    tuning = metrics.results_table(dev)
    tuning.insert(0, "family", tuning["model"].map({n: f for f, c in FAMILIES.items() for n in c}))
    tables_dir.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(tables_dir / "tuning_dev_results.csv", index=False)
    winners = {family: validation.select_best(results, list(candidates))[0] for family, candidates in FAMILIES.items()}
    (tables_dir / "models_selected.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    print("Winners (lowest WAPE over horizons 1-14 on the development folds):", winners)
    return winners


def final_models(winners: dict[str, str]) -> dict[str, models.Forecaster]:
    """The models that are reported: fixed baselines plus the winner of every family."""
    chosen = {name: make() for name, make in FIXED_BASELINES.items()}
    for family, winner in winners.items():
        chosen[winner] = ALL_CANDIDATES[winner]()
    return chosen


def run_final(panel: features.SeriesPanel, winners: dict[str, str], cache_dir: Path, budget: float | None) -> int:
    """Run the final models on every fold that is still missing (this is where the hold-out is first used)."""
    return validation.run_tasks(panel, final_models(winners), validation.make_folds(panel.n_days), cache_dir, budget)


def collect_tables(cache_dir: Path, tables_dir: Path, winners: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Write forecasts and result tables for the final models. Candidates that lost never appear."""
    alias = {winner: family for family, winner in winners.items()}
    names = list(FIXED_BASELINES) + list(winners.values())
    forecasts = validation.collect(cache_dir, names)
    forecasts["model"] = forecasts["model"].replace(alias)

    unselected = [name for name in ALL_CANDIDATES if name not in winners.values()]
    leaked = validation.collect(cache_dir, unselected)
    n_holdout_rows_of_losers = int((leaked["split"] == validation.HOLDOUT).sum()) if len(leaked) else 0
    assert n_holdout_rows_of_losers == 0, "a candidate that was not selected was run on the hold-out"

    tables_dir.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(tables_dir / "forecasts.csv.gz", index=False)
    out = {}
    for split in (validation.DEV, validation.HOLDOUT):
        out[split] = metrics.results_table(forecasts[forecasts["split"] == split])
        out[split].to_csv(tables_dir / f"results_{split}.csv", index=False)
    holdout = forecasts[forecasts["split"] == validation.HOLDOUT]
    metrics.per_atm_errors(holdout).to_csv(tables_dir / "per_atm_errors_holdout.csv", index=False)
    timings = validation.collect_timings(cache_dir)
    used = timings[timings["model"].isin(names)]
    used.assign(model=used["model"].replace(alias)).to_csv(tables_dir / "timings.csv", index=False)
    summary = {
        "winners": winners,
        "n_folds": int(forecasts["fold"].nunique()),
        "n_dev_folds": int(forecasts.loc[forecasts["split"] == validation.DEV, "fold"].nunique()),
        "n_holdout_folds": int(forecasts.loc[forecasts["split"] == validation.HOLDOUT, "fold"].nunique()),
        "holdout_rows_of_unselected_candidates": n_holdout_rows_of_losers,
        "compute_seconds_final_models": float(used["seconds"].sum()),
        "compute_seconds_all_tuning_candidates": float(timings["seconds"].sum()),
        "ets_fallbacks": int(used["fallbacks"].fillna(0).sum()) if "fallbacks" in used else 0,
    }
    (tables_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out


def smoke(n_series: int = 8) -> pd.DataFrame:
    """A tiny end-to-end run (8 ATMs, 3 folds, 4 models) in a temporary folder; used by CI."""
    panel = load_panel(n_series=n_series)
    folds = validation.make_folds(panel.n_days)
    chosen = [folds[0], folds[1], folds[12]]
    smoke_models = {name: make() for name, make in FIXED_BASELINES.items()}
    smoke_models["ridge_alpha_10"] = ALL_CANDIDATES["ridge_alpha_10"]()
    with tempfile.TemporaryDirectory() as cache:
        validation.run_tasks(panel, smoke_models, chosen, Path(cache), verbose=False)
        forecasts = validation.collect(Path(cache))
    table = metrics.results_table(forecasts)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return table


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.evaluate", description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["tune", "holdout", "collect", "smoke"])
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB_PATH)
    parser.add_argument("--cache", type=Path, default=validation.DEFAULT_CACHE_DIR)
    parser.add_argument("--tables", type=Path, default=TABLES_DIR)
    parser.add_argument("--budget", type=float, default=None, help="seconds after which no new task is started")
    args = parser.parse_args(argv)

    if args.step == "smoke":
        smoke()
        return 0
    panel = load_panel(args.db)
    if args.step == "tune":
        winners = tune_all(panel, args.cache, args.tables, args.budget)
        return 0 if winners else 3  # exit code 3 = unfinished, call again
    winners_file = args.tables / "models_selected.json"
    if not winners_file.exists():
        print("Run 'tune' first: the winners are not known yet.")
        return 1
    winners = json.loads(winners_file.read_text(encoding="utf-8"))
    if args.step == "holdout":
        missing = run_final(panel, winners, args.cache, args.budget)
        print(f"{missing} tasks still to run." if missing else "All final tasks finished.")
        return 3 if missing else 0
    tables = collect_tables(args.cache, args.tables, winners)
    for split, table in tables.items():
        print(f"\n== results on the {split} folds ==")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
