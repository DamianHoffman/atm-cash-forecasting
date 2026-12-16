"""Forecasting models. Every model answers the same question:

    "It is the end of day ``origin``. What will each ATM withdraw on days origin+1 ... origin+14?"

and returns an array of shape (horizon, n_series). A model may only use days <= origin.

Baselines (the bar every other model has to clear):

* ``naive``: repeat the last known day.
* ``seasonal_naive_7``: repeat the value of the same weekday from the last known week.
* ``mean_same_weekday_4w``: average of the same weekday over the last four known weeks.

Statistical model: Holt-Winters exponential smoothing (ETS) with additive weekly seasonality.

Global machine-learning models (one model for all ATMs): Ridge regression and histogram gradient
boosting, with the DIRECT multi-step strategy: a separate model for each horizon h = 1..14.
Direct beats recursive here because (1) errors do not feed back into the inputs, so they do not
compound over 14 steps, (2) each model can specialise (the same-weekday lag that matters for
h = 3 is not the one for h = 10) and (3) the calendar of the target day is known in advance, so
no predicted values are needed as inputs.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from atmcast import features
from atmcast.features import SeriesPanel


class Forecaster(Protocol):
    """Interface shared by all models."""

    name: str
    info: dict[str, float]

    def forecast(self, panel: SeriesPanel, origin: int, horizon: int = 14) -> np.ndarray: ...


def _same_weekday_values(panel: SeriesPanel, origin: int, h: int, n_weeks: int) -> np.ndarray:
    """The last ``n_weeks`` known values of the weekday of day origin+h (shape: n_weeks x n_series)."""
    first_week = -(-h // 7)
    return np.stack([panel.filled[origin + h - 7 * (first_week + j)] for j in range(n_weeks)])


class Naive:
    name = "naive"

    def __init__(self) -> None:
        self.info: dict[str, float] = {}

    def forecast(self, panel: SeriesPanel, origin: int, horizon: int = 14) -> np.ndarray:
        return np.repeat(panel.filled[origin][None, :], horizon, axis=0)


class SeasonalNaive:
    name = "seasonal_naive_7"

    def __init__(self) -> None:
        self.info: dict[str, float] = {}

    def forecast(self, panel: SeriesPanel, origin: int, horizon: int = 14) -> np.ndarray:
        return np.stack([_same_weekday_values(panel, origin, h, 1)[0] for h in range(1, horizon + 1)])


class MeanSameWeekday:
    name = "mean_same_weekday_4w"

    def __init__(self, n_weeks: int = 4) -> None:
        self.n_weeks = n_weeks
        self.info: dict[str, float] = {}

    def forecast(self, panel: SeriesPanel, origin: int, horizon: int = 14) -> np.ndarray:
        return np.stack(
            [_same_weekday_values(panel, origin, h, self.n_weeks).mean(axis=0) for h in range(1, horizon + 1)]
        )


class HoltWinters:
    """Holt-Winters exponential smoothing per ATM: level + additive weekly seasonality.

    Fitted on the whole known history of every ATM (expanding window). If a fit fails or returns
    non-finite numbers, that ATM falls back to the seasonal-naive forecast; the number of such
    fallbacks is reported in ``info`` so it is never hidden.
    """

    def __init__(self, name: str = "ets_holt_winters", damped_trend: bool | None = None) -> None:
        self.name = name
        self.damped_trend = damped_trend  # None = no trend, True = damped additive trend
        self.info: dict[str, float] = {}

    def forecast(self, panel: SeriesPanel, origin: int, horizon: int = 14) -> np.ndarray:
        fallback = SeasonalNaive().forecast(panel, origin, horizon)
        out = np.empty((horizon, panel.n_series))
        n_fallbacks = 0
        for s in range(panel.n_series):
            history = panel.filled[: origin + 1, s]
            history = history[np.argmax(~np.isnan(history)) :]  # drop leading NaNs (series not started)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ExponentialSmoothing(
                        history,
                        trend=None if self.damped_trend is None else "add",
                        damped_trend=bool(self.damped_trend),
                        seasonal="add",
                        seasonal_periods=7,
                        initialization_method="estimated",
                    ).fit()
                    prediction = np.asarray(model.forecast(horizon), dtype=float)
                if not np.all(np.isfinite(prediction)):
                    raise ValueError("non-finite forecast")
            except Exception:  # noqa: BLE001 - any numerical failure falls back, and is counted
                prediction = fallback[:, s]
                n_fallbacks += 1
            out[:, s] = np.clip(prediction, 0.0, None)
        self.info = {"fallbacks": float(n_fallbacks)}
        return out


class GlobalDirect:
    """One scikit-learn regressor per horizon, trained on all ATMs together (global model).

    The target is the withdrawal divided by the ATM's trailing 28-day mean, and the prediction is
    multiplied back. Training rows for a forecast made at ``origin`` only contain targets that
    were already known at that origin (see ``features.training_rows``). ``stride`` uses every
    n-th origin day to save time: neighbouring days are almost duplicates.
    """

    def __init__(self, name: str, make_estimator: Callable[[], object], stride: int = 2) -> None:
        self.name = name
        self.make_estimator = make_estimator
        self.stride = stride
        self.info: dict[str, float] = {}

    def forecast(self, panel: SeriesPanel, origin: int, horizon: int = 14) -> np.ndarray:
        out = np.empty((horizon, panel.n_series))
        n_train = 0
        for h in range(1, horizon + 1):
            train = features.training_rows(panel, origin, h, self.stride)
            estimator = self.make_estimator()
            estimator.fit(train.X, train.y)
            now = features.build_features(panel, np.array([origin]), h)
            if not np.all(np.isfinite(now.scale)):
                raise ValueError("an ATM has no valid 28-day level at the forecast origin")
            out[h - 1] = np.clip(estimator.predict(now.X) * now.scale, 0.0, None)
            n_train = len(train.y)
        self.info = {"training_rows_last_horizon": float(n_train)}
        return out


def make_ridge(alpha: float) -> Callable[[], object]:
    """Ridge regression on standardised features (alpha = strength of the L2 penalty)."""
    return lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def make_hgb(
    max_leaf_nodes: int = 15,
    max_iter: int = 100,
    learning_rate: float = 0.1,
    min_samples_leaf: int = 40,
    l2_regularization: float = 1.0,
    loss: str = "squared_error",
) -> Callable[[], object]:
    """Histogram gradient boosting with a fixed seed and no early stopping (fully deterministic)."""
    return lambda: HistGradientBoostingRegressor(
        loss=loss,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=max_iter,
        learning_rate=learning_rate,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        early_stopping=False,
        random_state=0,
    )
