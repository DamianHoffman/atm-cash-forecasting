"""Tests for atmcast.simulate with small hand-made tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from atmcast import simulate


def forecasts(dev_actuals: list[float], holdout_actuals: list[float]) -> pd.DataFrame:
    """One model, one ATM; one 14-day window per value: week A has actual sum = value, forecast sum = 70 (10 per day)."""
    rows = []
    for split, values, offset in (("dev", dev_actuals, 0), ("holdout", holdout_actuals, len(dev_actuals))):
        for i, total in enumerate(values):
            for horizon in range(1, 15):
                rows.append({"model": "m", "split": split, "fold": offset + i, "series_id": "T1", "horizon": horizon,
                             "y_pred": 10.0, "y_true": total / 7 if horizon <= 7 else 10.0})
    return pd.DataFrame(rows)


def test_weekly_table_sums_forecasts_and_actuals_and_drops_incomplete_weeks() -> None:
    frame = forecasts([70.0, 77.0], [70.0])
    frame.loc[(frame["fold"] == 1) & (frame["horizon"] == 3), "y_true"] = np.nan  # one missing actual day in fold 1, week A

    weekly = simulate.weekly_table(frame)

    week_a = weekly[weekly["week"] == simulate.WEEKS[0]].set_index("fold")
    assert week_a.loc[0, "actual"] == pytest.approx(70.0) and week_a.loc[0, "forecast"] == 70.0
    assert 1 not in week_a.index  # incomplete week skipped
    assert len(weekly[weekly["week"] == simulate.WEEKS[1]]) == 3  # week B unaffected


def test_buffer_is_a_quantile_of_development_errors_only() -> None:
    dev = [70.0 * (1 + e) for e in (-0.1, 0.0, 0.1, 0.2, 0.3)]  # relative errors -10% ... +30%
    weekly = simulate.weekly_table(forecasts(dev, [1000.0, 1000.0]))  # a wild hold-out must not change the buffer

    buffers = simulate.buffer_fractions(weekly, "m", 0.5)

    assert buffers[simulate.WEEKS[0]] == pytest.approx(0.1)  # median of the five development errors
    assert simulate.buffer_fractions(weekly, "m", 0.0)[simulate.WEEKS[0]] == 0.0  # never negative


def test_stock_outs_and_idle_cash_on_the_holdout() -> None:
    dev = [70.0 * (1 + e) for e in (0.0, 0.1, 0.2, 0.3, 0.4)]
    weekly = simulate.weekly_table(forecasts(dev, [70.0, 105.0]))  # hold-out week A: +0% and +50%

    result = simulate.simulate(weekly, ["m"], (0.5,)).iloc[0]

    buffer_a = 0.2  # median of 0, .1, .2, .3, .4
    cash = 70.0 * (1 + buffer_a)
    assert result["buffer_week_A_%"] == pytest.approx(100 * buffer_a)
    # week A: one of two hold-out weeks needs more than the cash (105 > 84); week B: actual = forecast, buffer 0 -> no stock-out
    assert result["stock_out_rate_%"] == pytest.approx(100 * 1 / 4)
    assert result["unserved_demand_%"] == pytest.approx(100 * (105 - cash) / (70 + 105 + 70 + 70))
    assert result["idle_cash_%_of_demand"] == pytest.approx(100 * (cash - 70) / (70 + 105 + 70 + 70))


def test_idle_cash_at_a_given_stock_out_rate_is_interpolated() -> None:
    curve = pd.DataFrame({"stock_out_rate_%": [20.0, 10.0, 0.0], "idle_cash_%_of_demand": [5.0, 15.0, 40.0]})

    assert simulate.idle_at_stock_out(curve, 5.0) == pytest.approx(27.5)
    assert np.isnan(simulate.idle_at_stock_out(curve, 30.0))
