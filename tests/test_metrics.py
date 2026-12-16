"""Tests for atmcast.metrics on small examples that can be checked by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from atmcast import metrics

ACTUAL = np.array([10.0, 20.0, 0.0, 30.0])
FORECAST = np.array([12.0, 18.0, 4.0, 30.0])  # errors: +2, -2, +4, 0


def test_basic_metrics_on_a_hand_computed_example() -> None:
    assert metrics.mae(ACTUAL, FORECAST) == pytest.approx(2.0)  # (2+2+4+0)/4
    assert metrics.rmse(ACTUAL, FORECAST) == pytest.approx(np.sqrt(6.0))  # (4+4+16+0)/4 = 6
    assert metrics.wape(ACTUAL, FORECAST) == pytest.approx(8 / 60)  # sum|e| / sum|actual|
    assert metrics.bias(ACTUAL, FORECAST) == pytest.approx(4 / 60)  # (+2-2+4+0) / 60


def test_wape_is_defined_when_an_actual_is_zero_where_mape_would_explode() -> None:
    assert np.isfinite(metrics.wape(np.array([0.0, 5.0]), np.array([1.0, 5.0])))


def test_missing_actuals_are_ignored() -> None:
    assert metrics.mae(np.array([10.0, np.nan]), np.array([12.0, 100.0])) == 2.0


def test_seasonal_naive_scale_and_mase() -> None:
    history = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    # lag-7 differences: 3-1, 4-2, ..., 9-7  -> 2, 2, 2, 2, 2, 2, 2  = mean 2
    assert metrics.seasonal_naive_scale(history) == pytest.approx(2.0)
    assert metrics.mase(np.array([10.0, 12.0]), np.array([11.0, 10.0]), scale=2.0) == pytest.approx(0.75)  # MAE 1.5 / 2


def test_seasonal_naive_scale_skips_pairs_with_missing_values() -> None:
    history = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 3.0, 4.0])
    # lag-7 pairs: (3, 1) -> |3-1| = 2 ; (4, nan) is skipped  =>  scale = 2
    assert metrics.seasonal_naive_scale(history) == pytest.approx(2.0)


def test_results_table_groups_by_model_and_horizon_and_drops_missing_actuals() -> None:
    rows = []
    for horizon in range(1, 15):
        rows.append({"model": "a", "horizon": horizon, "y_true": 10.0, "y_pred": 12.0, "mase_scale": 2.0})
        rows.append({"model": "b", "horizon": horizon, "y_true": 10.0, "y_pred": 10.0 + (horizon > 7) * 10, "mase_scale": 2.0})
    rows.append({"model": "a", "horizon": 3, "y_true": np.nan, "y_pred": 99.0, "mase_scale": 2.0})  # unscorable

    table = metrics.results_table(pd.DataFrame(rows)).set_index(["model", "horizon_days"])

    assert table.loc[("a", "1-7"), "n_forecasts"] == 7
    assert table.loc[("a", "1-14"), "n_forecasts"] == 14
    assert table.loc[("a", "1-7"), "MAE"] == 2.0 and table.loc[("a", "1-7"), "MASE"] == 1.0
    assert table.loc[("b", "1-7"), "WAPE_%"] == 0.0
    assert table.loc[("b", "1-14"), "WAPE_%"] == pytest.approx(100 * 70 / 140)  # 7 errors of 10 over 14 actuals of 10
    assert table.loc[("a", "1-14"), "bias_%"] == pytest.approx(20.0)  # always +2 on a level of 10
