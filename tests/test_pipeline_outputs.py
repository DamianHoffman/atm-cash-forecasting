"""Tests for the command-line entry point, the Power BI export and the report builders.

The report builders read the tables written by the full pipeline; those tests are skipped when the
pipeline has not been run (for example in a fresh clone in CI).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atmcast import business_summary, cli, db, excel_report, export_powerbi, facts, findings, results_summary, slides
from tests.test_db import synthetic_long

PIPELINE_OUTPUTS = Path("reports/tables/forecasts.csv.gz")
needs_pipeline = pytest.mark.skipif(not (PIPELINE_OUTPUTS.exists() and db.DEFAULT_DB_PATH.exists() and Path("reports/tables/error_event.csv").exists()),
                                    reason="run the full pipeline first (python -m atmcast all)")


def test_cli_lists_every_step_and_all_runs_in_a_sensible_order() -> None:
    assert set(cli.ALL_ORDER) <= set(cli.STEPS) and "smoke" in cli.STEPS
    order = cli.ALL_ORDER
    assert order.index("data") < order.index("db") < order.index("evaluate") < order.index("analyze") < order.index("report") < order.index("summary")


def test_cli_rejects_an_unknown_step() -> None:
    with pytest.raises(SystemExit):
        cli.main(["no-such-step"])


def test_every_model_has_a_display_name() -> None:
    assert set(facts.MODEL_ORDER) <= set(facts.DISPLAY_NAMES)


def test_powerbi_export_writes_flat_tables_with_the_expected_columns(tmp_path: Path) -> None:
    database = tmp_path / "t.sqlite"
    db.build_database(database, synthetic_long(), {"source": "synthetic"})
    dates = pd.date_range("1997-01-06", periods=84, freq="D")
    rows = []
    for model, bias in (("hgb_direct", 0.5), (facts.BASELINE, 1.0), (facts.SEASONAL, 2.0)):
        rows.append(pd.DataFrame({"model": model, "split": "dev", "fold": 0, "origin_date": dates[0], "target_date": dates, "horizon": 1, "series_id": "T1",
                                  "y_true": 10.0, "y_pred": 10.0 + bias, "mase_scale": 2.0}))
    tables = tmp_path / "tables"
    tables.mkdir()
    pd.concat(rows).to_csv(tables / "forecasts.csv.gz", index=False)
    for split in ("dev", "holdout"):
        pd.DataFrame({"model": ["hgb_direct", facts.BASELINE], "horizon_days": "1-14", "WAPE_%": [5.0, 10.0]}).to_csv(tables / f"results_{split}.csv", index=False)

    paths = export_powerbi.export(database, tables, tmp_path / "out")

    assert {p.name for p in paths} == {"dim_atm.csv", "dim_calendar.csv", "fact_actuals.csv", "fact_forecast.csv", "fact_quality_issues.csv", "results_models.csv", "monitor_rolling_wape.csv"}
    fact = pd.read_csv(tmp_path / "out" / "fact_forecast.csv")
    assert {"abs_error", "scaled_error", "week_in_window", "weekday_name"} <= set(fact.columns)
    assert fact["abs_error"].max() == pytest.approx(2.0)
    assert len(pd.read_csv(tmp_path / "out" / "dim_atm.csv")) == 6
    rolling = pd.read_csv(tmp_path / "out" / "monitor_rolling_wape.csv")
    assert set(rolling["model"]) == {"hgb_direct", facts.BASELINE, facts.SEASONAL}
    assert rolling.loc[rolling["model"] == "hgb_direct", "rolling_28d_wape_%"].iloc[0] == pytest.approx(5.0)  # error 0.5 on 10


@needs_pipeline
def test_excel_workbook_has_formulas_and_the_expected_sheets(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    path = excel_report.build_workbook(tmp_path / "w.xlsx")

    workbook = load_workbook(path)
    assert workbook.sheetnames == ["README", "Forecast_vs_Actual", "Accuracy_by_ATM", "Accuracy_by_Weekday", "Summary", "Cash_Simulation"]
    assert str(workbook["Accuracy_by_ATM"]["D2"].value).startswith("=SUMIFS(")  # accuracy figures are formulas, not typed numbers
    assert str(workbook["Forecast_vs_Actual"]["J2"].value).startswith("=G2-F2")


@needs_pipeline
def test_deck_has_five_slides_with_notes(tmp_path: Path) -> None:
    from pptx import Presentation

    deck = Presentation(str(slides.build_deck(tmp_path / "d.pptx")))

    assert len(deck.slides) == 5
    assert all(slide.has_notes_slide and slide.notes_slide.notes_text_frame.text for slide in deck.slides)


@needs_pipeline
def test_documents_are_built_from_computed_numbers() -> None:
    best = facts.best_model()
    summary = results_summary.build()
    business = business_summary.build()
    log = findings.build()

    assert best in summary and "Candidate CV bullets" in summary
    assert "How good is it?" in business and "Recommendation" in business
    assert log.count("## FND-") == 3
    assert "{" not in summary and "}" not in summary  # no unformatted template fields left


def test_data_dictionary_describes_every_database_column_and_model_feature(tmp_path: Path) -> None:
    import sqlite3

    from atmcast import features

    database = tmp_path / "dict.sqlite"
    db.build_database(database, synthetic_long())
    text = Path("docs/data_dictionary.md").read_text(encoding="utf-8")
    with sqlite3.connect(database) as connection:
        tables = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        views = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type = 'view'")]
        columns = {(t, c[1]) for t in tables for c in connection.execute(f"PRAGMA table_info({t})")}

    assert all(f"`{t}`" in text for t in tables + views), "a table or view is missing in the data dictionary"
    assert all(f"| {c} " in text or f"`{c}`" in text or c in text for _, c in columns)
    # features are listed individually or as a range such as "lag0 ... lag6"
    import re

    documented = set(re.findall(r"[a-z_0-9]+", text))
    for prefix, first, last in re.findall(r"([a-z_]+?)(\d+) \.\.\. \1(\d+)", text):
        documented |= {f"{prefix}{i}" for i in range(int(first), int(last) + 1)}
    missing = [name for name in features.FEATURE_NAMES if name not in documented]
    assert not missing, f"features not described in the data dictionary: {missing}"
