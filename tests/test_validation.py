"""Tests for the validation design: fold order, no overlap, no leakage, hold-out isolation, caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atmcast import features, metrics, models, validation
from tests.test_features import make_wide, panel_from

N_DAYS = 320  # enough history for 16 windows of 14 days plus a warm-up


def synthetic_panel(n_days: int = N_DAYS, seed: int = 0) -> features.SeriesPanel:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1996-03-18", periods=n_days, freq="D")
    weekly = np.array([1.0, 1.1, 1.3, 1.6, 1.4, 0.7, 0.9])[dates.day_of_week]
    values = 10 * weekly[:, None] * rng.uniform(0.8, 1.2, size=(n_days, 5))
    values[rng.random(values.shape) < 0.03] = np.nan
    wide = pd.DataFrame(values, index=pd.Index(dates, name="date"), columns=[f"T{k}" for k in range(1, 6)])
    return panel_from(wide)


def test_folds_are_ordered_contiguous_and_end_at_the_last_day() -> None:
    folds = validation.make_folds(791)

    assert len(folds) == 16
    assert [f.split for f in folds] == ["dev"] * 12 + ["holdout"] * 4
    assert folds[-1].last_target == 790  # the last day of the data
    for previous, current in zip(folds, folds[1:], strict=False):
        assert current.origin == previous.origin + 14  # expanding window: the origin moves forward
        assert current.first_target == previous.last_target + 1  # windows touch but never overlap
    assert all(f.first_target == f.origin + 1 and f.last_target - f.origin == 14 for f in folds)
    assert folds[12].first_target == 735  # the 56-day hold-out is the original NN5 test period


def test_not_enough_history_is_refused() -> None:
    with pytest.raises(ValueError, match="Not enough history"):
        validation.make_folds(200)


def test_training_data_always_precedes_the_test_window() -> None:
    panel = synthetic_panel()
    folds = validation.make_folds(panel.n_days)
    previous_rows = 0
    for fold in folds:
        for horizon in (1, 7, 14):
            rows = features.training_rows(panel, fold.origin, horizon)
            assert (rows.origin + horizon).max() <= fold.origin  # every training TARGET is known at the origin
            assert (rows.origin + horizon).max() < fold.first_target  # ... and lies before the test window
        rows_now = len(features.training_rows(panel, fold.origin, 7).y)
        assert rows_now > previous_rows  # expanding window: each fold trains on more data
        previous_rows = rows_now


def test_select_best_ignores_the_holdout() -> None:
    def rows(model: str, split: str, error: float) -> list[dict]:
        return [{"model": model, "split": split, "horizon": h, "y_true": 10.0, "y_pred": 10.0 + error, "mase_scale": 1.0} for h in range(1, 15)]

    base = rows("a", "dev", 1.0) + rows("b", "dev", 2.0)
    holdout_favours_b = base + rows("a", "holdout", 50.0) + rows("b", "holdout", 0.0)
    holdout_favours_a = base + rows("a", "holdout", 0.0) + rows("b", "holdout", 50.0)

    assert validation.select_best(pd.DataFrame(base), ["a", "b"])[0] == "a"
    assert validation.select_best(pd.DataFrame(holdout_favours_b), ["a", "b"])[0] == "a"
    assert validation.select_best(pd.DataFrame(holdout_favours_a), ["a", "b"])[0] == "a"


class Spy:
    """A forecaster that records the origins it is asked for."""

    def __init__(self, name: str, origins: list[int]) -> None:
        self.name, self.origins, self.info = name, origins, {}

    def forecast(self, panel: features.SeriesPanel, origin: int, horizon: int = 14) -> np.ndarray:
        self.origins.append(origin)
        return np.ones((horizon, panel.n_series))


def test_tuning_never_runs_a_model_on_the_holdout_folds(tmp_path: Path) -> None:
    panel = synthetic_panel()
    folds = validation.make_folds(panel.n_days)
    seen: list[int] = []

    missing, outcome = validation.tune(panel, {"spy": lambda: Spy("spy", seen)}, folds, cache_dir=tmp_path)

    last_dev_origin = max(f.origin for f in folds if f.split == "dev")
    assert missing == 0 and outcome is not None
    assert sorted(seen) == sorted(f.origin for f in folds if f.split == "dev")
    assert max(seen) <= last_dev_origin


def test_corrupting_the_holdout_period_cannot_change_tuning(tmp_path: Path) -> None:
    clean = synthetic_panel()
    folds = validation.make_folds(clean.n_days)
    first_holdout_day = next(f.first_target for f in folds if f.split == "holdout")
    rng = np.random.default_rng(9)
    wide = pd.DataFrame(clean.actual.copy(), index=clean.dates, columns=list(clean.series_ids))
    wide.iloc[first_holdout_day:] = rng.uniform(0, 1000, size=wide.iloc[first_holdout_day:].shape)
    corrupted = panel_from(wide)

    def candidates() -> dict:
        return {
            "naive": models.Naive,
            "seasonal": models.SeasonalNaive,
            "ridge_1": lambda: models.GlobalDirect("ridge_1", models.make_ridge(1.0), stride=3),
            "ridge_100": lambda: models.GlobalDirect("ridge_100", models.make_ridge(100.0), stride=3),
        }

    _, (best_clean, table_clean) = validation.tune(clean, candidates(), folds, cache_dir=tmp_path / "a")
    _, (best_bad, table_bad) = validation.tune(corrupted, candidates(), folds, cache_dir=tmp_path / "b")

    assert best_clean == best_bad
    pd.testing.assert_frame_equal(table_clean, table_bad)  # identical, to the last digit
    frames_clean = validation.collect(tmp_path / "a")
    frames_bad = validation.collect(tmp_path / "b")
    pd.testing.assert_frame_equal(frames_clean, frames_bad)


def test_run_tasks_is_resumable_and_uses_the_cache(tmp_path: Path) -> None:
    panel = synthetic_panel()
    folds = validation.make_folds(panel.n_days)[:3]
    calls: list[int] = []
    forecasters = {"spy": Spy("spy", calls)}

    assert validation.run_tasks(panel, forecasters, folds, tmp_path, verbose=False) == 0
    assert len(calls) == 3
    assert validation.run_tasks(panel, forecasters, folds, tmp_path, verbose=False) == 0
    assert len(calls) == 3  # nothing was recomputed
    assert len(validation.collect(tmp_path)) == 3 * 14 * panel.n_series
    assert set(validation.collect_timings(tmp_path)["fold"]) == {0, 1, 2}


def test_run_tasks_stops_when_the_time_budget_is_used_up(tmp_path: Path) -> None:
    panel = synthetic_panel()
    folds = validation.make_folds(panel.n_days)[:4]

    remaining = validation.run_tasks(panel, {"spy": Spy("spy", [])}, folds, tmp_path, time_budget_s=-1.0, verbose=False)

    assert remaining == 4  # a negative budget is exhausted immediately: nothing started, nothing lost


def test_forecast_frame_aligns_forecasts_with_actuals() -> None:
    panel = synthetic_panel()
    fold = validation.make_folds(panel.n_days)[5]
    forecast = np.arange(14 * panel.n_series, dtype=float).reshape(14, panel.n_series)

    frame = validation.forecast_frame(panel, fold, "demo", forecast)

    assert len(frame) == 14 * panel.n_series
    row = frame[(frame["horizon"] == 3) & (frame["series_id"] == "T2")].iloc[0]
    target = fold.origin + 3
    assert row["target_date"] == panel.dates[target]
    np.testing.assert_equal(row["y_true"], panel.actual[target, 1])
    assert row["y_pred"] == forecast[2, 1]
    assert row["origin_date"] == panel.dates[fold.origin]
    expected_scale = metrics.seasonal_naive_scale(panel.actual[: fold.origin + 1, 1])
    assert row["mase_scale"] == pytest.approx(expected_scale)
