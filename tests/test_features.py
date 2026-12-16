"""Leakage tests for atmcast.features: nothing known only AFTER the origin may influence a feature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from atmcast import features
from atmcast.calendar_features import build_calendar

N_DAYS, N_SERIES = 200, 4


def make_wide(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1996-03-18", periods=N_DAYS, freq="D")
    weekly = np.array([1.0, 1.1, 1.3, 1.6, 1.4, 0.7, 0.9])[dates.day_of_week]
    values = 10 * weekly[:, None] * rng.uniform(0.8, 1.2, size=(N_DAYS, N_SERIES))
    values[rng.random(values.shape) < 0.05] = np.nan  # 5% missing
    values[rng.random(values.shape) < 0.02] = 0.0
    return pd.DataFrame(values, index=pd.Index(dates, name="date"), columns=[f"T{k}" for k in range(1, N_SERIES + 1)])


def panel_from(wide: pd.DataFrame) -> features.SeriesPanel:
    calendar = build_calendar(wide.index[0], wide.index[-1] + pd.Timedelta(days=14))
    return features.make_panel(wide, calendar)


def corrupt_future(wide: pd.DataFrame, origin: int, seed: int = 1) -> pd.DataFrame:
    """Replace every value after the origin by random numbers and NaNs."""
    rng = np.random.default_rng(seed)
    changed = wide.copy()
    future = changed.iloc[origin + 1 :]
    noise = rng.uniform(0, 500, size=future.shape)
    noise[rng.random(noise.shape) < 0.3] = np.nan
    changed.iloc[origin + 1 :] = noise
    return changed


@pytest.mark.parametrize("horizon", [1, 3, 7, 8, 14])
def test_features_at_the_origin_ignore_all_future_values(horizon: int) -> None:
    wide, origin = make_wide(), 120
    reference = features.build_features(panel_from(wide), np.array([origin]), horizon)

    altered = features.build_features(panel_from(corrupt_future(wide, origin)), np.array([origin]), horizon)

    np.testing.assert_array_equal(reference.X, altered.X)  # exactly equal, NaN included
    np.testing.assert_array_equal(reference.scale, altered.scale)


def test_the_check_is_not_vacuous_features_do_react_to_the_past() -> None:
    wide, origin = make_wide(), 120
    reference = features.build_features(panel_from(wide), np.array([origin]), 7)
    changed = wide.copy()
    changed.iloc[origin - 2] = 1000.0  # a value that IS known at the origin

    altered = features.build_features(panel_from(changed), np.array([origin]), 7)

    assert not np.array_equal(reference.X, altered.X)


def test_imputation_uses_only_the_past() -> None:
    wide = make_wide()
    values = wide.to_numpy()
    reference = features.impute_past_only(values)
    changed = values.copy()
    day = 100
    changed[day + 1 :] = np.random.default_rng(3).uniform(0, 500, size=changed[day + 1 :].shape)

    altered = features.impute_past_only(changed)

    np.testing.assert_array_equal(reference[: day + 1], altered[: day + 1])


def test_imputation_toy_example_matches_the_definition() -> None:
    # Mondays of one ATM: 100, 110, [missing], 150, 160  -> the gap is filled with median(100, 110) = 105.
    values = np.full((29, 1), 20.0)
    values[0, 0], values[7, 0], values[14, 0], values[21, 0], values[28, 0] = 100.0, 110.0, np.nan, 150.0, 160.0

    filled = features.impute_past_only(values)

    assert filled[14, 0] == 105.0  # not the whole-series median (130), which would use the future
    assert filled[21, 0] == 150.0  # observed values are untouched


def test_imputation_falls_back_to_earlier_observations_and_leaves_the_start_empty() -> None:
    values = np.array([[np.nan], [4.0], [np.nan], [8.0], [np.nan]])

    filled = features.impute_past_only(values)

    assert np.isnan(filled[0, 0])  # nothing known yet
    assert filled[2, 0] == 4.0  # no same-weekday value: median of everything earlier
    assert filled[4, 0] == 6.0  # median(4, 8)


def test_same_weekday_features_point_at_days_known_at_the_origin() -> None:
    wide, origin = make_wide(), 120
    panel = panel_from(wide)
    for horizon in range(1, 15):
        features_h = features.build_features(panel, np.array([origin]), horizon)
        week = -(-horizon // 7)
        for j in range(4):
            source_day = origin + horizon - 7 * (week + j)
            assert source_day <= origin  # known at the origin ...
            assert (origin + horizon - source_day) % 7 == 0  # ... and the same weekday as the target
            expected = panel.filled[source_day] / panel.mean28[origin]
            np.testing.assert_allclose(features_h.column(f"same_weekday_{j + 1}"), expected)


def test_calendar_features_describe_the_target_day() -> None:
    wide, origin, horizon = make_wide(), 120, 5
    panel = panel_from(wide)

    row = features.build_features(panel, np.array([origin]), horizon)

    target_weekday = wide.index[origin + horizon].day_of_week
    for d in range(7):
        assert row.column(f"target_weekday_{d}")[0] == float(d == target_weekday)


def test_training_rows_only_contain_targets_known_at_the_forecast_origin() -> None:
    panel = panel_from(make_wide())
    last_origin = 150
    for horizon in (1, 7, 14):
        rows = features.training_rows(panel, last_origin, horizon, stride=2)

        assert rows.origin.max() + horizon <= last_origin  # the target day is not after the forecast origin
        assert rows.origin.min() >= features.MIN_ORIGIN
        assert np.isfinite(rows.y).all() and np.isfinite(rows.X).all()
        assert len(np.unique(rows.origin)) > 10


def test_training_rows_do_not_change_when_the_future_changes() -> None:
    wide, last_origin = make_wide(), 150
    reference = features.training_rows(panel_from(wide), last_origin, 7)

    altered = features.training_rows(panel_from(corrupt_future(wide, last_origin)), last_origin, 7)

    np.testing.assert_array_equal(reference.X, altered.X)
    np.testing.assert_array_equal(reference.y, altered.y)


def test_rolling_statistics_match_a_direct_computation() -> None:
    wide = make_wide()
    panel = panel_from(wide)
    t = 90

    window = panel.filled[t - 27 : t + 1]
    np.testing.assert_allclose(panel.mean28[t], window.mean(axis=0))
    np.testing.assert_allclose(panel.std28[t], window.std(axis=0), atol=1e-9)
    np.testing.assert_allclose(panel.mean7[t], panel.filled[t - 6 : t + 1].mean(axis=0))
    observed = wide.to_numpy()[t - 27 : t + 1]
    np.testing.assert_allclose(panel.zero_frac28[t], np.nansum(observed == 0, axis=0) / np.sum(~np.isnan(observed), axis=0))
