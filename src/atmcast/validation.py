"""Time-based validation: rolling-origin (walk-forward) folds, cached evaluation and model selection.

Design (all numbers are computed from the data length, nothing is hard-coded to a date):

* The last 16 windows of 14 days are evaluated. Window j has its origin on the day before the
  window starts; the forecast is made from data up to the origin only.
* The first 12 windows are the DEVELOPMENT folds: they are used for model selection and tuning.
* The last 4 windows (56 days, the same span as the original NN5 competition test period) are the
  FINAL HOLD-OUT: models are chosen first, and only the chosen ones are run on the hold-out.
* Training windows are expanding (all data up to the origin), never shuffled.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from atmcast import metrics
from atmcast.features import MAX_HORIZON, MIN_ORIGIN, SeriesPanel
from atmcast.models import Forecaster

DEFAULT_CACHE_DIR = Path("reports/cache")
DEV, HOLDOUT = "dev", "holdout"


@dataclass(frozen=True)
class Fold:
    """One forecast: made at ``origin`` (last known day) for days first_target ... last_target."""

    index: int
    split: str
    origin: int
    first_target: int
    last_target: int


def make_folds(n_days: int, horizon: int = MAX_HORIZON, n_dev: int = 12, n_holdout: int = 4) -> list[Fold]:
    """Consecutive, non-overlapping forecast windows that end on the last day of the data."""
    n_folds = n_dev + n_holdout
    start = n_days - horizon * n_folds
    if start - 1 < MIN_ORIGIN:
        raise ValueError("Not enough history before the first evaluation window.")
    return [
        Fold(
            index=j,
            split=DEV if j < n_dev else HOLDOUT,
            origin=start + horizon * j - 1,
            first_target=start + horizon * j,
            last_target=start + horizon * (j + 1) - 1,
        )
        for j in range(n_folds)
    ]


def forecast_frame(panel: SeriesPanel, fold: Fold, model_name: str, forecast: np.ndarray) -> pd.DataFrame:
    """Turn a (horizon, n_series) forecast into one row per forecast, joined with the actuals."""
    horizon = forecast.shape[0]
    scales = np.array([metrics.seasonal_naive_scale(panel.actual[: fold.origin + 1, s]) for s in range(panel.n_series)])
    target_days = fold.origin + np.arange(1, horizon + 1)
    return pd.DataFrame(
        {
            "model": model_name,
            "split": fold.split,
            "fold": fold.index,
            "origin_date": panel.dates[fold.origin],
            "target_date": np.repeat(panel.dates[target_days].to_numpy(), panel.n_series),
            "horizon": np.repeat(np.arange(1, horizon + 1), panel.n_series),
            "series_id": np.tile(np.array(panel.series_ids), horizon),
            "y_true": panel.actual[target_days].reshape(-1),
            "y_pred": forecast.reshape(-1),
            "mase_scale": np.tile(scales, horizon),
        }
    )


def _paths(cache_dir: Path, model: str, fold: Fold) -> tuple[Path, Path]:
    stem = f"{model}__fold{fold.index:02d}"
    return cache_dir / f"{stem}.csv.gz", cache_dir / f"{stem}.json"


def run_tasks(
    panel: SeriesPanel,
    forecasters: dict[str, Forecaster],
    folds: list[Fold],
    cache_dir: Path = DEFAULT_CACHE_DIR,
    time_budget_s: float | None = None,
    verbose: bool = True,
) -> int:
    """Run every (model, fold) that is not cached yet. Returns how many tasks are still missing.

    Each task is written to its own file, so a long run can be split over several calls:
    ``time_budget_s`` stops starting new tasks once the budget is used up.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    pending = [(name, fold) for name, model in forecasters.items() for fold in folds if not _paths(cache_dir, model.name, fold)[0].exists()]
    done = 0
    for name, fold in pending:
        if time_budget_s is not None and time.perf_counter() - started > time_budget_s:
            break
        model = forecasters[name]
        t0 = time.perf_counter()
        forecast = model.forecast(panel, fold.origin, fold.last_target - fold.origin)
        seconds = time.perf_counter() - t0
        csv_path, meta_path = _paths(cache_dir, model.name, fold)
        forecast_frame(panel, fold, model.name, forecast).to_csv(csv_path, index=False)
        meta_path.write_text(json.dumps({"model": model.name, "fold": fold.index, "seconds": seconds, **model.info}), encoding="utf-8")
        done += 1
        if verbose:
            print(f"  {model.name:28s} fold {fold.index:2d} ({fold.split:7s}) {seconds:6.1f} s", flush=True)
    return len(pending) - done


def collect(cache_dir: Path = DEFAULT_CACHE_DIR, models: list[str] | None = None) -> pd.DataFrame:
    """Load all cached forecasts (optionally only some models) into one DataFrame."""
    frames = []
    for path in sorted(cache_dir.glob("*.csv.gz")):
        if models is not None and path.name.split("__fold")[0] not in models:
            continue
        frames.append(pd.read_csv(path, parse_dates=["origin_date", "target_date"]))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def collect_timings(cache_dir: Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    """Seconds spent per task (and other task information such as ETS fallbacks)."""
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(cache_dir.glob("*.json"))]
    return pd.DataFrame(rows)


def select_best(results: pd.DataFrame, candidates: list[str]) -> tuple[str, pd.DataFrame]:
    """Pick the candidate with the lowest WAPE (horizons 1-14) on the DEVELOPMENT folds only.

    Rows of any other split are ignored on purpose: the hold-out must never influence a choice.
    """
    dev = results[(results["split"] == DEV) & results["model"].isin(candidates)]
    table = metrics.results_table(dev)
    table = table[table["horizon_days"] == "1-14"].sort_values("WAPE_%").reset_index(drop=True)
    return str(table.loc[0, "model"]), table


def tune(
    panel: SeriesPanel,
    candidates: dict[str, Callable[[], Forecaster]],
    folds: list[Fold],
    cache_dir: Path = DEFAULT_CACHE_DIR,
    time_budget_s: float | None = None,
) -> tuple[int, tuple[str, pd.DataFrame] | None]:
    """Run all candidates on the development folds and, once finished, choose the best one.

    Returns (tasks still missing, (best name, comparison table)) - the second part is None until
    every candidate has been run on every development fold.
    """
    dev_folds = [fold for fold in folds if fold.split == DEV]
    models = {name: make() for name, make in candidates.items()}
    missing = run_tasks(panel, models, dev_folds, cache_dir, time_budget_s)
    if missing:
        return missing, None
    return 0, select_best(collect(cache_dir, list(candidates)), list(candidates))
