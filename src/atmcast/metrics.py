"""Forecast accuracy metrics. No plain MAPE: it explodes when the actual is close to zero.

* MAE   mean absolute error (same units as the data).
* RMSE  root mean squared error (punishes big misses more).
* WAPE  weighted absolute percentage error = sum |error| / sum |actual| (safe with zeros).
* MASE  MAE divided by the MAE of the seasonal-naive forecast (lag 7) measured on the training
        data. MASE < 1 means "better than repeating last week's value".
* bias  sum(forecast - actual) / sum(actual): positive = over-forecasting (too much cash).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEASON = 7


def _clean(actual: np.ndarray, forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    keep = ~(np.isnan(actual) | np.isnan(forecast))
    return actual[keep], forecast[keep]


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    a, f = _clean(actual, forecast)
    return float(np.mean(np.abs(f - a)))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    a, f = _clean(actual, forecast)
    return float(np.sqrt(np.mean((f - a) ** 2)))


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    a, f = _clean(actual, forecast)
    total = np.sum(np.abs(a))
    return float(np.sum(np.abs(f - a)) / total) if total > 0 else float("nan")


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    a, f = _clean(actual, forecast)
    total = np.sum(np.abs(a))
    return float(np.sum(f - a) / total) if total > 0 else float("nan")


def seasonal_naive_scale(history: np.ndarray, season: int = SEASON) -> float:
    """MAE of the seasonal-naive forecast on the history (pairs with a missing value are skipped)."""
    history = np.asarray(history, dtype=float)
    if len(history) <= season:
        return float("nan")
    errors = np.abs(history[season:] - history[:-season])
    errors = errors[~np.isnan(errors)]
    return float(errors.mean()) if len(errors) else float("nan")


def mase(actual: np.ndarray, forecast: np.ndarray, scale: float) -> float:
    a, f = _clean(actual, forecast)
    return float(np.mean(np.abs(f - a)) / scale) if scale and scale > 0 else float("nan")


HORIZON_GROUPS = {"1-7": 7, "1-14": 14}


def results_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per model and horizon group.

    ``forecasts`` has the columns model, horizon, y_true, y_pred and mase_scale (one row per
    forecast). Rows whose actual is missing are dropped: nothing can be scored against them.
    "1-7" means the first 7 forecast days, "1-14" all 14.
    """
    scored = forecasts.dropna(subset=["y_true", "y_pred"])
    rows = []
    for model in scored["model"].unique():
        for group, limit in HORIZON_GROUPS.items():
            part = scored[(scored["model"] == model) & (scored["horizon"] <= limit)]
            error = part["y_pred"] - part["y_true"]
            valid = part["mase_scale"] > 0
            rows.append(
                {
                    "model": model,
                    "horizon_days": group,
                    "n_forecasts": len(part),
                    "MAE": float(error.abs().mean()),
                    "RMSE": float(np.sqrt((error**2).mean())),
                    "MASE": float((error.abs()[valid] / part.loc[valid, "mase_scale"]).mean()),
                    "WAPE_%": float(100 * error.abs().sum() / part["y_true"].abs().sum()),
                    "bias_%": float(100 * error.sum() / part["y_true"].abs().sum()),
                }
            )
    return pd.DataFrame(rows)


def per_atm_errors(forecasts: pd.DataFrame, max_horizon: int = 14) -> pd.DataFrame:
    """WAPE and MASE for every model and ATM (the basis for the per-ATM error distribution)."""
    scored = forecasts.dropna(subset=["y_true", "y_pred"])
    scored = scored[scored["horizon"] <= max_horizon].assign(
        abs_error=lambda d: (d["y_pred"] - d["y_true"]).abs()
    )
    scored = scored.assign(scaled_error=scored["abs_error"] / scored["mase_scale"].where(scored["mase_scale"] > 0))
    grouped = scored.groupby(["model", "series_id"])
    table = pd.DataFrame(
        {
            "WAPE_%": 100 * grouped["abs_error"].sum() / grouped["y_true"].sum(),
            "MASE": grouped["scaled_error"].mean(),
            "MAE": grouped["abs_error"].mean(),
        }
    )
    return table.reset_index()
