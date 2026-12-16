"""Panel of ATM series, past-only imputation and leakage-free features for direct forecasting.

Vocabulary used below:

* **origin** t: the last day whose value is known when the forecast is made.
* **horizon** h: how many days after the origin the forecast is for (target day = t + h).
* **direct strategy**: one model per horizon h answers "given everything known at day t, what
  will the withdrawal be at day t + h?". Features use only days <= t; the calendar of the target
  day t + h is allowed because the calendar is known in advance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_ORIGIN = 28  # first origin with a full 28-day history and all lags available
MAX_HORIZON = 14
SCALE_WINDOW = 28

FEATURE_NAMES: tuple[str, ...] = (
    ("log_scale",)
    + tuple(f"lag{k}" for k in range(7))
    + tuple(f"same_weekday_{j}" for j in range(1, 5))
    + ("same_weekday_mean4", "mean7", "mean14", "std7", "std28", "zero_frac28", "missing_frac28")
    + tuple(f"target_weekday_{d}" for d in range(7))
    + (
        "day_of_month",
        "days_to_month_end",
        "is_month_end",
        "is_payday_window",
        "is_holiday",
        "is_day_before_holiday",
        "is_day_after_holiday",
        "year_sin",
        "year_cos",
    )
)


def impute_past_only(values: np.ndarray, n_weeks: int = 4) -> np.ndarray:
    """Fill missing values using ONLY observations from before the missing day.

    ``values`` has one row per consecutive day and one column per ATM. A missing day gets the
    median of the last ``n_weeks`` observed values of the same weekday (every 7th row going back).
    If there is no such value it gets the median of all earlier observations; if the series has
    not started yet the value stays NaN. Because the fill for day d never looks at days after d,
    the filled series up to any origin is the same whatever happens later.
    """
    filled = np.array(values, dtype=float)
    n_days, n_series = filled.shape
    for s in range(n_series):
        column = values[:, s]
        earlier: list[float] = []
        for t in range(n_days):
            if np.isnan(column[t]):
                same_weekday = [column[u] for u in range(t - 7, -1, -7) if not np.isnan(column[u])][:n_weeks]
                if same_weekday:
                    filled[t, s] = np.median(same_weekday)
                elif earlier:
                    filled[t, s] = np.median(earlier)
            else:
                earlier.append(column[t])
    return filled


def _trailing_sum(array: np.ndarray, window: int) -> np.ndarray:
    """Sum of the last ``window`` rows (including the current one); NaN before the window is full."""
    cumulative = np.cumsum(np.vstack([np.zeros((1, array.shape[1])), array]), axis=0)
    out = np.full(array.shape, np.nan)
    out[window - 1 :] = cumulative[window:] - cumulative[:-window]
    return out


def _trailing_mean_std(filled: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    valid = ~np.isnan(filled)
    x = np.where(valid, filled, 0.0)
    count = _trailing_sum(valid.astype(float), window)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = _trailing_sum(x, window) / count
        variance = _trailing_sum(x * x, window) / count - mean * mean
    mean[count < window / 2] = np.nan
    return mean, np.sqrt(np.clip(variance, 0.0, None))


@dataclass(frozen=True)
class SeriesPanel:
    """All ATM series as aligned arrays (rows = days, columns = ATMs) plus rolling statistics."""

    dates: pd.DatetimeIndex
    series_ids: tuple[str, ...]
    actual: np.ndarray  # raw values, NaN = missing (this is what forecasts are scored against)
    filled: np.ndarray  # past-only imputed values (this is what models see)
    mean7: np.ndarray
    mean14: np.ndarray
    mean28: np.ndarray
    std7: np.ndarray
    std28: np.ndarray
    zero_frac28: np.ndarray
    missing_frac28: np.ndarray
    calendar: dict[str, np.ndarray]  # arrays over the data days plus the padding days

    @property
    def n_days(self) -> int:
        return self.actual.shape[0]

    @property
    def n_series(self) -> int:
        return self.actual.shape[1]


def make_panel(wide: pd.DataFrame, calendar: pd.DataFrame) -> SeriesPanel:
    """Build the panel from a wide table (days x ATMs) and the calendar table (data days + padding)."""
    actual = wide.to_numpy(dtype=float)
    filled = impute_past_only(actual)
    mean7, std7 = _trailing_mean_std(filled, 7)
    mean14, _ = _trailing_mean_std(filled, 14)
    mean28, std28 = _trailing_mean_std(filled, SCALE_WINDOW)
    observed = ~np.isnan(actual)
    zeros = _trailing_sum(((actual == 0) & observed).astype(float), SCALE_WINDOW)
    n_observed = _trailing_sum(observed.astype(float), SCALE_WINDOW)
    with np.errstate(invalid="ignore", divide="ignore"):
        zero_frac28 = zeros / n_observed
    missing_frac28 = 1.0 - n_observed / SCALE_WINDOW

    calendar = calendar.set_index("date").loc[wide.index[0] :]
    if len(calendar) < len(wide) + MAX_HORIZON or not calendar.index[: len(wide)].equals(wide.index):
        raise ValueError("The calendar must cover every data day plus at least 14 further days.")
    day_of_year = calendar.index.day_of_year.to_numpy()
    arrays = {name: calendar[name].to_numpy() for name in (
        "weekday", "day_of_month", "days_to_month_end", "is_month_end", "is_payday_window",
        "is_uk_bank_holiday", "is_day_before_holiday", "is_day_after_holiday")}
    arrays["year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    arrays["year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return SeriesPanel(
        dates=wide.index, series_ids=tuple(wide.columns), actual=actual, filled=filled,
        mean7=mean7, mean14=mean14, mean28=mean28, std7=std7, std28=std28,
        zero_frac28=zero_frac28, missing_frac28=missing_frac28, calendar=arrays,
    )


@dataclass(frozen=True)
class FeatureSet:
    """Feature rows for one horizon. Rows are ordered origin by origin, ATM by ATM."""

    X: np.ndarray  # (n_rows, n_features), column order = FEATURE_NAMES
    y: np.ndarray  # target divided by the ATM's 28-day mean (NaN if the actual is missing or in the future)
    scale: np.ndarray  # the 28-day mean used for scaling (multiply predictions by it)
    origin: np.ndarray  # origin day index of every row
    series: np.ndarray  # ATM index of every row
    horizon: int

    def column(self, name: str) -> np.ndarray:
        return self.X[:, FEATURE_NAMES.index(name)]


def build_features(panel: SeriesPanel, origins: np.ndarray, horizon: int) -> FeatureSet:
    """Build the features for the given origins and one horizon, using only days <= origin.

    Every value taken from the series is divided by the ATM's trailing 28-day mean (``scale``)
    so that one model can serve ATMs of very different size. Lags: the last 7 days, and the last
    four values of the same weekday as the target day that were already known at the origin.
    """
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}")
    origins = np.asarray(origins, dtype=int)
    if origins.min() < MIN_ORIGIN:
        raise ValueError(f"origins must be >= {MIN_ORIGIN}")
    n_origins, n_series = len(origins), panel.n_series

    scale = panel.mean28[origins]
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, np.nan)
    columns: dict[str, np.ndarray] = {"log_scale": np.log1p(scale)}
    for k in range(7):
        columns[f"lag{k}"] = panel.filled[origins - k] / scale
    first_week = -(-horizon // 7)  # ceil(h / 7): the same weekday one or two weeks before the target
    same_weekday = []
    for j in range(4):
        index = origins + horizon - 7 * (first_week + j)  # always <= origin
        same_weekday.append(panel.filled[index] / scale)
        columns[f"same_weekday_{j + 1}"] = same_weekday[-1]
    columns["same_weekday_mean4"] = np.mean(same_weekday, axis=0)
    columns["mean7"] = panel.mean7[origins] / scale
    columns["mean14"] = panel.mean14[origins] / scale
    columns["std7"] = panel.std7[origins] / scale
    columns["std28"] = panel.std28[origins] / scale
    columns["zero_frac28"] = panel.zero_frac28[origins]
    columns["missing_frac28"] = panel.missing_frac28[origins]

    target = origins + horizon  # calendar features describe the target day (known in advance)

    def calendar_column(name: str) -> np.ndarray:
        return np.broadcast_to(panel.calendar[name][target][:, None].astype(float), (n_origins, n_series))

    for d in range(7):
        columns[f"target_weekday_{d}"] = (calendar_column("weekday") == d).astype(float)
    for name, source in (
        ("day_of_month", "day_of_month"), ("days_to_month_end", "days_to_month_end"),
        ("is_month_end", "is_month_end"), ("is_payday_window", "is_payday_window"),
        ("is_holiday", "is_uk_bank_holiday"), ("is_day_before_holiday", "is_day_before_holiday"),
        ("is_day_after_holiday", "is_day_after_holiday"), ("year_sin", "year_sin"), ("year_cos", "year_cos"),
    ):
        columns[name] = calendar_column(source)

    X = np.stack([columns[name].reshape(-1) for name in FEATURE_NAMES], axis=1)
    y = np.full((n_origins, n_series), np.nan)
    known = target < panel.n_days
    y[known] = panel.actual[target[known]] / scale[known]
    return FeatureSet(
        X=X, y=y.reshape(-1), scale=scale.reshape(-1),
        origin=np.repeat(origins, n_series), series=np.tile(np.arange(n_series), n_origins), horizon=horizon,
    )


def training_origins(last_origin: int, horizon: int, stride: int = 1) -> np.ndarray:
    """Origins whose target day is already known at ``last_origin`` (target = origin + h <= last_origin).

    The grid is anchored at the most recent usable origin, so the newest data are always included.
    """
    newest = last_origin - horizon
    return np.arange(newest, MIN_ORIGIN - 1, -stride)[::-1]


def training_rows(panel: SeriesPanel, last_origin: int, horizon: int, stride: int = 1) -> FeatureSet:
    """Training rows for a forecast made at ``last_origin``: finite features and an observed target."""
    features = build_features(panel, training_origins(last_origin, horizon, stride), horizon)
    keep = np.isfinite(features.y) & np.isfinite(features.X).all(axis=1)
    return FeatureSet(
        X=features.X[keep], y=features.y[keep], scale=features.scale[keep],
        origin=features.origin[keep], series=features.series[keep], horizon=horizon,
    )
