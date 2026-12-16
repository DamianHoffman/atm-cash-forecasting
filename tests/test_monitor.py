"""Tests for atmcast.monitor on synthetic archives and the synthetic database."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atmcast import db, monitor
from tests.test_db import synthetic_long

DAYS = pd.date_range("1997-01-01", periods=120, freq="D")


def make_archive(model_error: np.ndarray, baseline_error: float = 4.0) -> pd.DataFrame:
    """One ATM, actual 20 every day; the model's forecast is off by ``model_error[day]``; the baseline by a constant."""
    rows = []
    for model, errors in (("good", model_error), ("mean_same_weekday_4w", np.full(len(DAYS), baseline_error)), ("seasonal_naive_7", np.full(len(DAYS), 6.0))):
        rows.append(pd.DataFrame({"model": model, "target_date": DAYS, "series_id": "T1", "horizon": 1, "y_true": 20.0, "y_pred": 20.0 + errors, "mase_scale": 2.0}))
    return pd.concat(rows, ignore_index=True)


def prepared(archive: pd.DataFrame, tmp_path: Path) -> pd.DataFrame:
    path = tmp_path / "archive.csv.gz"
    archive.to_csv(path, index=False)
    return monitor.load_archive(path)


def test_window_accuracy_matches_hand_computation(tmp_path: Path) -> None:
    archive = prepared(make_archive(np.full(len(DAYS), 2.0)), tmp_path)

    acc = monitor.window_accuracy(archive, "good", DAYS[60])

    assert acc.wape == pytest.approx(100 * 2.0 / 20.0)  # constant error 2 on a level of 20
    assert acc.mase == pytest.approx(1.0)  # 2 / mase_scale 2
    assert acc.bias == pytest.approx(10.0)  # always over-forecasts by 10%
    assert acc.n == 28


def test_incomplete_window_is_refused(tmp_path: Path) -> None:
    archive = prepared(make_archive(np.full(len(DAYS), 2.0)), tmp_path)

    with pytest.raises(ValueError, match="complete 28-day window"):
        monitor.window_accuracy(archive, "good", DAYS[10])


def test_stable_model_raises_no_forecast_flags(tmp_path: Path) -> None:
    archive = prepared(make_archive(np.full(len(DAYS), 1.0) * np.where(np.arange(len(DAYS)) % 2 == 0, 1.0, -1.0)), tmp_path)

    _, reference, flags = monitor.drift_flags(archive, "good", "mean_same_weekday_4w", DAYS[100])

    assert flags == [] and reference == pytest.approx(5.0)  # error 1 on 20 = 5%, unbiased because the sign alternates


def test_error_jump_in_the_last_window_is_flagged_as_drift_and_reference_ignores_it(tmp_path: Path) -> None:
    alternating = np.where(np.arange(len(DAYS)) % 2 == 0, 1.0, -1.0)
    errors = alternating.copy()
    errors[DAYS >= DAYS[100]] *= 3.0  # error triples from day 100 on
    archive = prepared(make_archive(errors), tmp_path)

    _, reference, flags = monitor.drift_flags(archive, "good", "mean_same_weekday_4w", DAYS[119])

    assert "ERROR_DRIFT" in flags
    assert reference == pytest.approx(5.0)  # the reference only uses windows that ended before the current one began


def test_model_worse_than_baseline_and_bias_are_flagged(tmp_path: Path) -> None:
    archive = prepared(make_archive(np.full(len(DAYS), 5.0), baseline_error=4.0), tmp_path)  # model always 5 too high, baseline 4

    _, _, flags = monitor.drift_flags(archive, "good", "mean_same_weekday_4w", DAYS[100])

    assert "MODEL_NOT_BETTER_THAN_BASELINE" in flags and "BIAS" in flags


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("monitor") / "m.sqlite"
    db.build_database(path, synthetic_long(), {"source": "synthetic"})
    return path


def test_zero_streak_and_missing_values_are_found_in_the_window(database: Path) -> None:
    checks, flags = monitor.data_quality_checks(database, pd.Timestamp("1997-01-28"))  # window 15-28 January

    assert checks["zero_streaks"][["series_id", "days"]].values.tolist() == [["T1", 3]]
    assert checks["missing_values"].set_index("series_id").loc["T1", "missing_days"] == 3
    assert {"ZERO_STREAK", "ATM_WITH_3_PLUS_MISSING_DAYS"} <= set(flags)


def test_feed_outage_and_extreme_values_are_found(database: Path) -> None:
    outage, outage_flags = monitor.data_quality_checks(database, pd.Timestamp("1997-03-07"))
    extreme, extreme_flags = monitor.data_quality_checks(database, pd.Timestamp("1997-02-28"))

    assert outage["feed_outage_days"]["date"].tolist() == ["1997-03-07"] and "FEED_OUTAGE_DAY" in outage_flags
    assert "1997-02-27" in extreme["extreme_values"]["date"].tolist() and "EXTREME_VALUES" in extreme_flags


def test_unexplained_network_low_day_is_flagged(database: Path) -> None:
    checks, flags = monitor.data_quality_checks(database, pd.Timestamp("1997-04-16"))

    assert checks["network_low_days"]["context"].tolist() == ["NO calendar reason"]
    assert "NETWORK_LOW_DAY_WITHOUT_CALENDAR_REASON" in flags


def test_quiet_period_has_no_data_flags(database: Path) -> None:
    _, flags = monitor.data_quality_checks(database, pd.Timestamp("1997-02-12"))

    assert flags == []


def test_report_is_written_with_status_and_actions(tmp_path: Path, database: Path) -> None:
    alternating = np.where(np.arange(len(DAYS)) % 2 == 0, 1.0, -1.0)
    errors = alternating.copy()
    errors[DAYS >= DAYS[100]] *= 3.0
    archive_path = tmp_path / "archive.csv.gz"
    make_archive(errors).to_csv(archive_path, index=False)

    result = monitor.monitor("1997-04-30", "good", database, archive_path)
    path = monitor.write_report(result, "good", tmp_path)

    text = path.read_text(encoding="utf-8")
    assert result.status == "ALERT" and "ERROR_DRIFT" in text and "Suggested actions" in text
    assert path.with_suffix(".json").exists()
