"""Excel workbook: forecast vs actual and accuracy by ATM and weekday (openpyxl).

The sheet ``Forecast_vs_Actual`` holds the hold-out forecasts (values computed by the pipeline). Every
error and every accuracy figure in the other sheets is an Excel formula on that sheet, so the
workbook recalculates when the data are edited. Numbers that Excel cannot reproduce (RMSE, MASE and
the results of other horizons come from Python) are typed in blue and reconciled with the
formulas in the sheet ``Summary``.

    python -m atmcast.excel_report

The committed workbook was recalculated with LibreOffice so that previewers show values; a file
created by this script is recalculated by Excel when it is opened.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from atmcast import db
from atmcast.facts import BASELINE, MODEL_ORDER, SEASONAL, collect_facts

OUTPUT_PATH = Path("reports/atmos_forecast_accuracy.xlsx")
TABLES_DIR = Path("reports/tables")
FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="13315C")
INPUT_FONT = Font(name=FONT, size=10, color="0000FF")
BASE_FONT = Font(name=FONT, size=10)
BOLD = Font(name=FONT, size=10, bold=True)
HEADER_FONT = Font(name=FONT, size=10, bold=True, color="FFFFFF")
TITLE_FONT = Font(name=FONT, size=14, bold=True, color="13315C")
THIN = Side(style="thin", color="BFBFBF")
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _header(ws, row: int, labels: list[str], widths: list[int] | None = None) -> None:
    for i, label in enumerate(labels, start=1):
        cell = ws.cell(row=row, column=i, value=label)
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        if widths:
            ws.column_dimensions[get_column_letter(i)].width = widths[i - 1]
    ws.row_dimensions[row].height = 42


def _put(ws, row: int, col: int, value, fmt: str | None = None, font: Font = BASE_FONT):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font = font
    if fmt:
        cell.number_format = fmt
    return cell


def _style_chart(chart: BarChart, title: str, x_title: str, y_title: str) -> None:
    chart.title, chart.x_axis.title, chart.y_axis.title = title, x_title, y_title
    chart.roundedCorners = False
    chart.title.overlay = False
    chart.x_axis.title.overlay = False
    chart.y_axis.title.overlay = False
    chart.legend.overlay = False
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.height, chart.width = 9, 17


def holdout_table(forecasts: pd.DataFrame, best: str, calendar: pd.DataFrame) -> pd.DataFrame:
    """One row per hold-out forecast with the actual and the forecasts of three models."""
    part = forecasts[(forecasts["split"] == "holdout") & forecasts["model"].isin([best, BASELINE, SEASONAL])]
    wide = part.pivot_table(index=["fold", "target_date", "horizon", "series_id"], columns="model", values="y_pred", aggfunc="first").reset_index()
    actual = part[part["model"] == best][["fold", "target_date", "horizon", "series_id", "y_true"]]
    table = wide.merge(actual, on=["fold", "target_date", "horizon", "series_id"], validate="one_to_one")
    table["weekday"] = table["target_date"].dt.day_name()
    table["atm_number"] = table["series_id"].str[1:].astype(int)
    return table.sort_values(["target_date", "atm_number"]).reset_index(drop=True)


def build_workbook(output: Path = OUTPUT_PATH, db_path: Path = db.DEFAULT_DB_PATH, tables_dir: Path = TABLES_DIR) -> Path:
    facts = collect_facts(db_path, tables_dir)
    best = facts["models"]["best"]
    forecasts = pd.read_csv(tables_dir / "forecasts.csv.gz", parse_dates=["origin_date", "target_date"])
    table = holdout_table(forecasts, best, db.read_calendar(db_path))
    n = len(table)
    last = n + 1
    span = facts["validation"]["spans"]["holdout"]
    atm_mean = db.query(db_path, "SELECT series_id, mean_value FROM v_atm_summary").set_index("series_id")["mean_value"]

    wb = Workbook()
    # ------------------------------------------------------------------ README
    ws = wb.active
    ws.title = "README"
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 110
    _put(ws, 1, 1, "ATMOS: ATM cash demand forecasts, accuracy workbook", font=TITLE_FONT)
    notes = [
        ("Purpose", "Compare forecasts with actual withdrawals on the hold-out period and show where the forecasts are accurate."),
        ("Hold-out period", f"{span[0]} to {span[1]} (4 forecast windows of 14 days, 111 ATMs). The models were chosen on earlier data; the hold-out was used once."),
        ("Models shown", f"{best} (best on the development windows), {BASELINE} (average of the same weekday over the last 4 weeks), {SEASONAL} (value of the same weekday last week)."),
        ("Data source", f"Run source: {facts['data']['source']} (NN5 competition data, ATM cash withdrawals in the UK, 1996-1998). Amounts are in the data's own units."),
        ("Sheets", "Forecast_vs_Actual: one row per forecast. Accuracy_by_ATM and Accuracy_by_Weekday: formulas (SUMIFS) on that sheet. Summary: headline numbers, reconciliation with Python, chart. Cash_Simulation: weekly refill simulation."),
        ("WAPE", "Weighted absolute percentage error = sum of |forecast - actual| / sum of actual. Safe when single days are close to zero (unlike MAPE)."),
        ("Bias", "Sum of (forecast - actual) / sum of actual. Positive = forecasts too high (too much cash)."),
        ("Colour code", "Blue text = value typed in from the pipeline (input). Black = formula. Filters are available on every table."),
        ("Assumptions", "Metrics use the 14-day forecasts of each window; no forecast is scored against a missing actual (the hold-out has none). Hold-out contains one network-wide abnormal day (see docs/error_analysis.md)."),
        ("Recalculation", "Formulas recalculate when the table is edited. If values show 0 in a previewer, open the file in Excel."),
    ]
    for i, (label, text) in enumerate(notes, start=3):
        _put(ws, i, 1, label, font=BOLD)
        cell = _put(ws, i, 2, text)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 32

    # ------------------------------------------------------------------ Forecast_vs_Actual
    fa = wb.create_sheet("Forecast_vs_Actual")
    labels = ["Date", "ATM", "Weekday", "Days ahead", "Window", "Actual", f"Forecast {best}", f"Forecast {BASELINE}", f"Forecast {SEASONAL}",
              f"Error {best} (forecast - actual)", f"|Error| {best}", f"|Error| {BASELINE}", f"|Error| {SEASONAL}"]
    _header(fa, 1, labels, [12, 8, 12, 9, 8, 10, 14, 16, 16, 18, 13, 13, 13])
    for r, row in enumerate(table.itertuples(index=False), start=2):
        _put(fa, r, 1, row.target_date.to_pydatetime(), "yyyy-mm-dd", INPUT_FONT)
        _put(fa, r, 2, row.series_id, font=INPUT_FONT)
        _put(fa, r, 3, row.weekday, font=INPUT_FONT)
        _put(fa, r, 4, int(row.horizon), "0", INPUT_FONT)
        _put(fa, r, 5, int(row.fold), "0", INPUT_FONT)
        _put(fa, r, 6, float(row.y_true), "0.00", INPUT_FONT)
        _put(fa, r, 7, float(getattr(row, best)), "0.00", INPUT_FONT)
        _put(fa, r, 8, float(getattr(row, BASELINE)), "0.00", INPUT_FONT)
        _put(fa, r, 9, float(getattr(row, SEASONAL)), "0.00", INPUT_FONT)
        _put(fa, r, 10, f"=G{r}-F{r}", "0.00")
        _put(fa, r, 11, f"=ABS(J{r})", "0.00")
        _put(fa, r, 12, f"=ABS(H{r}-F{r})", "0.00")
        _put(fa, r, 13, f"=ABS(I{r}-F{r})", "0.00")
    fa.freeze_panes = "C2"
    fa.auto_filter.ref = f"A1:M{last}"
    rng = lambda col: f"Forecast_vs_Actual!${col}$2:${col}${last}"  # noqa: E731

    # ------------------------------------------------------------------ Accuracy_by_ATM
    ws = wb.create_sheet("Accuracy_by_ATM")
    _header(ws, 1, ["ATM", "Mean daily demand (whole history)", "Forecasts (n)", f"WAPE {best}", f"WAPE {BASELINE}", f"WAPE {SEASONAL}",
                    f"Bias {best}", f"Improvement vs {BASELINE}", "Rank (1 = lowest WAPE)"], [8, 16, 11, 14, 16, 16, 12, 16, 14])
    atms = sorted(table["series_id"].unique(), key=lambda s: int(s[1:]))
    for r, atm in enumerate(atms, start=2):
        _put(ws, r, 1, atm, font=INPUT_FONT)
        _put(ws, r, 2, float(atm_mean[atm]), "0.0", INPUT_FONT)
        _put(ws, r, 3, f"=COUNTIF({rng('B')},$A{r})", "0")
        _put(ws, r, 4, f"=SUMIFS({rng('K')},{rng('B')},$A{r})/SUMIFS({rng('F')},{rng('B')},$A{r})", "0.0%")
        _put(ws, r, 5, f"=SUMIFS({rng('L')},{rng('B')},$A{r})/SUMIFS({rng('F')},{rng('B')},$A{r})", "0.0%")
        _put(ws, r, 6, f"=SUMIFS({rng('M')},{rng('B')},$A{r})/SUMIFS({rng('F')},{rng('B')},$A{r})", "0.0%")
        _put(ws, r, 7, f"=SUMIFS({rng('J')},{rng('B')},$A{r})/SUMIFS({rng('F')},{rng('B')},$A{r})", "0.0%")
        _put(ws, r, 8, f"=1-D{r}/E{r}", "0.0%")
        _put(ws, r, 9, f"=RANK(D{r},$D$2:$D${len(atms) + 1},1)", "0")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:I{len(atms) + 1}"
    ws.conditional_formatting.add(f"D2:D{len(atms) + 1}", ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="F8696B"))

    # ------------------------------------------------------------------ Accuracy_by_Weekday
    wd = wb.create_sheet("Accuracy_by_Weekday")
    _header(wd, 1, ["Weekday", "Forecasts (n)", f"WAPE {best}", f"WAPE {BASELINE}", f"WAPE {SEASONAL}", f"Bias {best}", f"Improvement vs {BASELINE}"], [14, 12, 14, 16, 16, 12, 16])
    for r, day in enumerate(WEEKDAYS, start=2):
        _put(wd, r, 1, day, font=INPUT_FONT)
        _put(wd, r, 2, f"=COUNTIF({rng('C')},$A{r})", "0")
        for col, src in ((3, "K"), (4, "L"), (5, "M")):
            _put(wd, r, col, f"=SUMIFS({rng(src)},{rng('C')},$A{r})/SUMIFS({rng('F')},{rng('C')},$A{r})", "0.0%")
        _put(wd, r, 6, f"=SUMIFS({rng('J')},{rng('C')},$A{r})/SUMIFS({rng('F')},{rng('C')},$A{r})", "0.0%")
        _put(wd, r, 7, f"=1-C{r}/D{r}", "0.0%")
    chart = BarChart()
    chart.type = "col"
    chart.add_data(Reference(wd, min_col=3, max_col=5, min_row=1, max_row=8), titles_from_data=True)
    chart.set_categories(Reference(wd, min_col=1, min_row=2, max_row=8))
    _style_chart(chart, "WAPE by weekday of the target day (hold-out)", "weekday", "WAPE")
    chart.y_axis.numFmt = "0%"
    wd.add_chart(chart, "A11")

    # ------------------------------------------------------------------ Summary
    sm = wb.create_sheet("Summary")
    sm.column_dimensions["A"].width = 38
    for col, width in zip("BCDEFGH", (16, 16, 16, 14, 14, 14, 14), strict=True):
        sm.column_dimensions[col].width = width
    _put(sm, 1, 1, "Hold-out accuracy, computed in this workbook (formulas on Forecast_vs_Actual)", font=TITLE_FONT)
    _header(sm, 3, ["Measure", best, BASELINE, SEASONAL])
    _put(sm, 4, 1, "MAE (mean |error|, data units)", font=BOLD)
    _put(sm, 5, 1, "WAPE", font=BOLD)
    _put(sm, 6, 1, "Bias (forecast - actual) / actual", font=BOLD)
    _put(sm, 7, 1, "Number of forecasts", font=BOLD)
    for col, (abs_col, fc_col) in zip((2, 3, 4), (("K", "G"), ("L", "H"), ("M", "I")), strict=True):
        _put(sm, 4, col, f"=AVERAGE({rng(abs_col)})", "0.00")
        _put(sm, 5, col, f"=SUM({rng(abs_col)})/SUM({rng('F')})", "0.0%")
        _put(sm, 6, col, f"=(SUM({rng(fc_col)})-SUM({rng('F')}))/SUM({rng('F')})", "0.0%")
        _put(sm, 7, col, f"=COUNT({rng(abs_col)})", "#,##0")
    _put(sm, 8, 1, f"WAPE improvement of {best} vs {BASELINE}", font=BOLD)
    _put(sm, 8, 2, "=1-B5/C5", "0.0%")
    _put(sm, 9, 1, f"WAPE improvement of {best} vs {SEASONAL}", font=BOLD)
    _put(sm, 9, 2, "=1-B5/D5", "0.0%")

    hold = facts["models"]["holdout"]
    row0 = 12
    _put(sm, row0 - 1, 1, "All models, hold-out (values computed by Python: reports/tables/results_holdout.csv)", font=TITLE_FONT)
    _header(sm, row0, ["Model", "Horizon (days)", "Forecasts", "MAE", "RMSE", "MASE", "WAPE", "Bias"])
    ordered = hold.assign(order=hold["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})).sort_values(["horizon_days", "order"], ascending=[False, True])
    for r, row in enumerate(ordered.itertuples(index=False), start=row0 + 1):
        _put(sm, r, 1, row.model, font=INPUT_FONT)
        _put(sm, r, 2, row.horizon_days, font=INPUT_FONT)
        _put(sm, r, 3, int(row.n_forecasts), "#,##0", INPUT_FONT)
        _put(sm, r, 4, float(row.MAE), "0.00", INPUT_FONT)
        _put(sm, r, 5, float(row.RMSE), "0.00", INPUT_FONT)
        _put(sm, r, 6, float(row.MASE), "0.000", INPUT_FONT)
        _put(sm, r, 7, float(getattr(row, "_6")) / 100, "0.0%", INPUT_FONT)
        _put(sm, r, 8, float(getattr(row, "_7")) / 100, "0.0%", INPUT_FONT)
    end = row0 + len(ordered)
    rec = end + 3
    _put(sm, rec - 1, 1, "Reconciliation: WAPE in this workbook vs WAPE computed by Python (horizons 1-14)", font=TITLE_FONT)
    _header(sm, rec, ["Model", "Workbook (formula)", "Python (input)", "Difference"])
    for k, (model, col) in enumerate(((best, "B"), (BASELINE, "C"), (SEASONAL, "D"))):
        r = rec + 1 + k
        _put(sm, r, 1, model, font=BOLD)
        _put(sm, r, 2, f"={col}5", "0.00%")
        _put(sm, r, 3, f'=INDEX($G${row0 + 1}:$G${end},MATCH(1,INDEX(($A${row0 + 1}:$A${end}=A{r})*($B${row0 + 1}:$B${end}="1-14"),0),0))', "0.00%")
        _put(sm, r, 4, f"=B{r}-C{r}", "0.0000%")
    chart = BarChart()
    chart.type = "bar"
    chart.add_data(Reference(sm, min_col=7, min_row=row0, max_row=row0 + len(MODEL_ORDER)), titles_from_data=True)
    chart.set_categories(Reference(sm, min_col=1, min_row=row0 + 1, max_row=row0 + len(MODEL_ORDER)))
    _style_chart(chart, "WAPE of all models, hold-out, days 1-14", "model", "WAPE")
    chart.legend = None
    chart.y_axis.numFmt = "0%"
    sm.add_chart(chart, f"A{rec + 6}")
    _put(sm, rec + 5, 1, "Note: the chart lists the horizon 1-14 rows (they come first in the table above).", font=BASE_FONT)

    # ------------------------------------------------------------------ Cash_Simulation
    cs = wb.create_sheet("Cash_Simulation")
    cash = facts["cash"]["headline"]
    _put(cs, 1, 1, "Weekly cash refill simulation on the hold-out (values from reports/tables/cash_simulation.csv)", font=TITLE_FONT)
    cols = ["model", "buffer_quantile", "buffer_week_A_%", "buffer_week_B_%", "dev_stock_out_rate_%", "stock_out_rate_%", "unserved_demand_%", "idle_cash_%_of_demand", "average_idle_cash_units", "cash_loaded_vs_demand"]
    _header(cs, 3, ["Model", "Buffer quantile", "Buffer week A (%)", "Buffer week B (%)", "Stock-outs, calibration windows (%)", "Stock-outs, hold-out (%)", "Unserved demand (%)", "Idle cash (% of demand)", "Average idle cash (units)", "Cash loaded / demand"], [22, 10, 12, 12, 16, 14, 14, 14, 14, 14])
    for r, row in enumerate(cash[cols].itertuples(index=False), start=4):
        for c, value in enumerate(row, start=1):
            _put(cs, r, c, value if c == 1 else float(value), None if c == 1 else ("0.00" if c != 2 else "0.00"), INPUT_FONT)
    notes_row = 5 + len(cash)
    for i, text in enumerate([
        "Buffer = quantile of past relative weekly errors (development windows), applied to the hold-out: cash = forecast x (1 + buffer).",
        "Stock-out = ATM-week whose actual demand exceeds the cash. Idle cash = cash left over. Weeks are independent (no carry-over of leftover cash).",
        "Assumptions and limits: docs/cash_simulation.md. Amounts are in the data's own units.",
    ]):
        _put(cs, notes_row + i, 1, text)

    for sheet in wb.worksheets:
        sheet.sheet_view.showGridLines = False if sheet.title in ("README", "Summary") else True
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    return output


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.excel_report", description="Write the Excel accuracy workbook.")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    print(f"Workbook written to {build_workbook(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
