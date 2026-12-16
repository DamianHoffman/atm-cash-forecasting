"""Tests for atmcast.models: baselines by hand, shape/sanity of every model, and no use of future data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from atmcast import models
from tests.test_features import corrupt_future, make_wide, panel_from


def all_models() -> dict:
    return {
        "naive": models.Naive(),
        "seasonal": models.SeasonalNaive(),
        "mean4": models.MeanSameWeekday(),
        "ets": models.HoltWinters(),
        "ridge": models.GlobalDirect("ridge", models.make_ridge(10.0), stride=4),
        "hgb": models.GlobalDirect("hgb", models.make_hgb(max_iter=20), stride=4),
    }


def test_baselines_match_hand_computation() -> None:
    panel = panel_from(make_wide())
    origin = 120

    naive = models.Naive().forecast(panel, origin, 14)
    seasonal = models.SeasonalNaive().forecast(panel, origin, 14)
    mean4 = models.MeanSameWeekday().forecast(panel, origin, 14)

    np.testing.assert_array_equal(naive[5], panel.filled[origin])
    np.testing.assert_array_equal(seasonal[0], panel.filled[origin - 6])  # day origin+1 is the weekday of origin-6
    np.testing.assert_array_equal(seasonal[6], panel.filled[origin])  # horizon 7 repeats the last day
    np.testing.assert_array_equal(seasonal[13], panel.filled[origin])  # horizon 14 too (two weeks ahead)
    np.testing.assert_allclose(
        mean4[2], np.mean([panel.filled[origin + 3 - 7 * k] for k in (1, 2, 3, 4)], axis=0)
    )


@pytest.mark.parametrize("name", ["naive", "seasonal", "mean4", "ets", "ridge", "hgb"])
def test_forecasts_are_finite_non_negative_and_correctly_shaped(name: str) -> None:
    panel = panel_from(make_wide())

    forecast = all_models()[name].forecast(panel, 120, 14)

    assert forecast.shape == (14, panel.n_series)
    assert np.isfinite(forecast).all() and (forecast >= 0).all()


@pytest.mark.parametrize("name", ["naive", "seasonal", "mean4", "ets", "ridge", "hgb"])
def test_no_model_looks_at_data_after_the_origin(name: str) -> None:
    wide, origin = make_wide(), 120
    reference = all_models()[name].forecast(panel_from(wide), origin, 14)

    altered = all_models()[name].forecast(panel_from(corrupt_future(wide, origin)), origin, 14)

    np.testing.assert_array_equal(reference, altered)


def test_holt_winters_reports_and_handles_fit_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    panel = panel_from(make_wide())

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("optimiser failed")

    monkeypatch.setattr(models, "ExponentialSmoothing", broken)
    model = models.HoltWinters()

    forecast = model.forecast(panel, 120, 14)

    assert model.info["fallbacks"] == panel.n_series  # every ATM used the fallback and it was counted
    np.testing.assert_array_equal(forecast, models.SeasonalNaive().forecast(panel, 120, 14))


def test_ridge_regularisation_shrinks_the_coefficients() -> None:
    panel = panel_from(make_wide())
    from atmcast import features

    train = features.training_rows(panel, 150, 7, stride=2)
    weak, strong = models.make_ridge(0.01)(), models.make_ridge(10_000.0)()
    weak.fit(train.X, train.y)
    strong.fit(train.X, train.y)

    assert np.abs(strong[-1].coef_).sum() < np.abs(weak[-1].coef_).sum()
