"""Five-slide PowerPoint for Cash Management (python-pptx). Every number comes from ``facts.collect_facts``.

    python -m atmcast.slides

Slides: 1 headline, 2 how it was tested, 3 how good it is, 4 where it fails, 5 recommendation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from atmcast.facts import BASELINE, DISPLAY_NAMES, MODEL_ORDER, SEASONAL, collect_facts

OUTPUT_PATH = Path("reports/atmos_cash_forecasting.pptx")
FIGURES = Path("reports/figures")
NAVY, BLUE, AMBER, RED, SOFT, TEXT, MUTED, WHITE, MID = (RGBColor.from_string(c) for c in ("0B2545", "13315C", "F2A541", "C8553D", "F4F6F8", "1F2933", "52606D", "FFFFFF", "8DA9C4"))
FONT = "Calibri"


def _background(slide, colour: RGBColor) -> None:
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = colour


def _text(slide, x, y, w, h, text: str, size: int = 16, bold: bool = False, colour: RGBColor = TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Inches(0.05)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.size, run.font.bold, run.font.name = Pt(size), bold, FONT
    run.font.color.rgb = colour
    return box


def _bullets(slide, x, y, w, h, items: list[str], size: int = 16, colour: RGBColor = TEXT, space: int = 10):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    for i, item in enumerate(items):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(space)
        run = paragraph.add_run()
        run.text = item
        run.font.size, run.font.name = Pt(size), FONT
        run.font.color.rgb = colour
    return box


def _rect(slide, x, y, w, h, fill: RGBColor, shape=MSO_SHAPE.RECTANGLE):
    rect = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill
    rect.line.fill.background()
    rect.shadow.inherit = False
    return rect


def _title(slide, text: str) -> None:
    _rect(slide, 0, 0, 13.333, 0.12, BLUE)
    _text(slide, 0.6, 0.35, 12.1, 1.1, text, size=30, bold=True, colour=NAVY, anchor=MSO_ANCHOR.MIDDLE)


def _card(slide, x, y, w, h, big: str, label: str, fill: RGBColor, big_colour: RGBColor, label_colour: RGBColor) -> None:
    _rect(slide, x, y, w, h, fill)
    _text(slide, x + 0.15, y + 0.2, w - 0.3, 1.1, big, size=44, bold=True, colour=big_colour, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    _text(slide, x + 0.2, y + 1.35, w - 0.4, h - 1.45, label, size=15, colour=label_colour, align=PP_ALIGN.CENTER)


def _notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _row(table: pd.DataFrame, model: str, group: str) -> pd.Series:
    return table[(table["model"] == model) & (table["horizon_days"] == group)].iloc[0]


def build_deck(output: Path = OUTPUT_PATH) -> Path:
    f = collect_facts()
    best, hold, dev = f["models"]["best"], f["models"]["holdout"], f["models"]["dev"]
    h14, h7 = _row(hold, best, "1-14"), _row(hold, best, "1-7")
    impr = f["improvement"]["holdout"]["1-14"]
    idle = f["cash"]["idle_at_5"]
    idle_cut = 100 * (1 - idle[best] / idle[SEASONAL])
    d, v = f["data"], f["validation"]
    spans = v["spans"]
    boot = f["bootstrap"]
    ci = boot[(boot["split"] == "holdout") & (boot["versus"] == BASELINE) & (boot["interval_by"] == "resampling 14-day windows")].iloc[0]
    season = f["season"]
    events = f["events"]
    ev = events[events["model"] == best].set_index("event")["WAPE_%"]
    sens = f["sensitivity"]
    s_all = float(sens[(sens["model"] == best) & (sens["split"] == "holdout") & (sens["days"] == "all days")]["WAPE_%"].iloc[0])
    s_clean = float(sens[(sens["model"] == best) & (sens["split"] == "holdout") & (sens["days"] != "all days")]["WAPE_%"].iloc[0])
    cash = f["cash"]["headline"]
    buf = cash[(cash["model"] == best) & (cash["buffer_quantile"] == 0.95)].iloc[0]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------------- 1 headline
    s = prs.slides.add_slide(blank)
    _background(s, NAVY)
    _text(s, 0.7, 0.7, 11.9, 1.6, "Forecasting ATM cash demand two weeks ahead", size=40, bold=True, colour=WHITE)
    _text(s, 0.7, 2.0, 11.9, 0.8, f"{d['n_series']} ATMs, 14-day forecasts, tested only on data the model had not seen", size=20, colour=MID)
    _card(s, 0.7, 3.2, 3.8, 2.5, f"{h14['WAPE_%']:.1f}%", f"average forecast error (WAPE) on the {spans['holdout'][0]} to {spans['holdout'][1]} hold-out", BLUE, AMBER, WHITE)
    _card(s, 4.77, 3.2, 3.8, 2.5, f"{impr['seasonal']['WAPE']:.0f}%", "lower error than repeating last week's value", BLUE, AMBER, WHITE)
    _card(s, 8.84, 3.2, 3.8, 2.5, f"{idle_cut:.0f}%", "less idle cash than that simple rule at the same 5% stock-out rate", BLUE, AMBER, WHITE)
    _text(s, 0.7, 6.55, 11.9, 0.5, "Data: NN5 competition data, ATM withdrawals in the UK (1996-1998). Method: gradient boosting, one model per forecast day.", size=12, colour=MID)
    _notes(s, f"Hold-out WAPE {h14['WAPE_%']:.2f}% (reports/tables/results_holdout.csv, horizon 1-14). Improvement over {SEASONAL}: WAPE {impr['seasonal']['WAPE']:.1f}%, MASE {impr['seasonal']['MASE']:.1f}%. "
              f"Idle cash at a 5% stock-out rate: {idle[best]:.1f}% of demand vs {idle[SEASONAL]:.1f}% (docs/cash_simulation.md). Data source of this run: {d['source']}.")

    # ---------------------------------------------------------------- 2 method
    s = prs.slides.add_slide(blank)
    _background(s, SOFT)
    _title(s, "Every forecast uses only data that was known on that day")
    train_days, dev_days, hold_days = d["n_days"] - 16 * 14, 12 * 14, 4 * 14
    total_w, x0 = 12.0, 0.65
    scale = total_w / d["n_days"]
    _rect(s, x0, 1.9, train_days * scale, 1.0, BLUE)
    _rect(s, x0 + train_days * scale, 1.9, dev_days * scale, 1.0, MID)
    _rect(s, x0 + (train_days + dev_days) * scale, 1.9, hold_days * scale, 1.0, AMBER)
    _text(s, x0, 1.95, train_days * scale, 0.9, f"Training history, grows with every forecast ({train_days} days at the start)", size=14, colour=WHITE, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    _text(s, x0 + train_days * scale, 1.95, dev_days * scale, 0.9, f"{v['n_dev_origins']} windows: choose models", size=13, colour=NAVY, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    _text(s, x0 + (train_days + dev_days) * scale, 1.95, hold_days * scale, 0.9, f"{v['n_holdout_origins']} windows: final test", size=12, colour=NAVY, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    _text(s, x0, 3.0, 12.0, 0.4, f"{d['first_day']}  ->  {d['last_day']}  ({d['n_days']} days per ATM). Each window is 14 days; the forecast for it is made from the days before it.", size=13, colour=MUTED)
    items = [
        ("Six models, simplest first", f"Three simple rules (repeat yesterday, same weekday last week, average of the last 4 same weekdays), Holt-Winters smoothing, Ridge regression and gradient boosting."),
        ("Choice before the final test", f"Settings were chosen only on the {v['n_dev_origins']} development windows; the {v['n_holdout_origins']} hold-out windows (56 days) were used once."),
        ("No peeking at the future", "Automated tests change all future values and check that the forecast does not move."),
    ]
    for i, (head, body) in enumerate(items):
        x = 0.65 + i * 4.1
        _rect(s, x, 3.75, 3.85, 2.9, WHITE)
        _rect(s, x, 3.75, 0.08, 2.9, AMBER)
        _text(s, x + 0.25, 3.9, 3.45, 0.7, head, size=18, bold=True, colour=NAVY)
        _text(s, x + 0.25, 4.55, 3.45, 2.0, body, size=16, colour=TEXT)
    _notes(s, f"{d['n_series']} ATMs x {d['n_days']} days = {d['n_rows']:,} rows. Windows are non-overlapping 14-day blocks; origin = day before the window. "
              f"{v['scored_forecasts']['dev']:,} scored forecasts on development windows, {v['scored_forecasts']['holdout']:,} on the hold-out. Tests: tests/test_features.py, test_validation.py, test_models.py.")

    # ---------------------------------------------------------------- 3 accuracy
    s = prs.slides.add_slide(blank)
    _background(s, SOFT)
    _title(s, f"Gradient boosting is the most accurate: {impr['seasonal']['WAPE']:.0f}% less error than repeating last week")
    ordered = [m for m in MODEL_ORDER if m != "naive"]
    values = {m: float(_row(hold, m, "1-14")["WAPE_%"]) for m in ordered}
    ordered.sort(key=lambda m: values[m])
    data = CategoryChartData()
    data.categories = [DISPLAY_NAMES[m] for m in ordered]
    data.add_series("WAPE, %", [round(values[m], 1) for m in ordered])
    frame = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.65), Inches(7.6), Inches(4.6), data)
    chart = frame.chart
    chart.has_legend = False
    chart.has_title = True
    chart.chart_title.text_frame.text = "Average forecast error on the hold-out (WAPE, lower is better)"
    chart.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    chart.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    chart.category_axis.reverse_order = True
    chart.category_axis.tick_labels.font.size = Pt(13)
    chart.category_axis.format.line.fill.background()
    chart.value_axis.visible = False
    chart.value_axis.has_major_gridlines = False
    plot = chart.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = '0.0"%"', False
    plot.data_labels.font.size = Pt(13)
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, m in enumerate(ordered):
        point = plot.series[0].points[i]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = AMBER if m == best else MID
    _text(s, 0.6, 6.3, 7.4, 0.6, f"Days 1-14 of each window, {v['scored_forecasts']['holdout']:,} forecasts. 'Repeat yesterday' (WAPE {float(_row(hold, 'naive', '1-14')['WAPE_%']):.0f}%) is left out of the chart.", size=12, colour=MUTED)
    cards = [
        (f"{float(h14['MASE']):.2f}", f"MASE: below 1 means better than repeating last week's value (that rule scores {float(_row(hold, SEASONAL, '1-14')['MASE']):.2f})"),
        (f"{impr['mean4']['WAPE']:.1f}%", f"better than the 4-week average, 95% interval {ci['ci_low_%']:.1f}% to {ci['ci_high_%']:.1f}% (resampling the 4 windows)"),
        (f"{season.loc['development: festive season (15 Dec - 31 Jan)', 'gain_vs_mean4_%']:.0f}% vs {season.loc['development: other days', 'gain_vs_mean4_%']:.0f}%", "advantage over the 4-week average in the festive season vs other days of the development period"),
    ]
    for i, (big, label) in enumerate(cards):
        y = 1.65 + i * 1.85
        _rect(s, 8.5, y, 4.3, 1.7, WHITE)
        _rect(s, 8.5, y, 0.08, 1.7, AMBER)
        _text(s, 8.7, y + 0.08, 4.0, 0.7, big, size=30, bold=True, colour=BLUE)
        _text(s, 8.7, y + 0.8, 4.0, 0.9, label, size=12, colour=TEXT)
    _notes(s, f"results_holdout.csv, horizon 1-14: WAPE {values}. MASE {float(h14['MASE']):.3f}. Improvement of {best} vs {BASELINE}: WAPE {impr['mean4']['WAPE']:.1f}%; bootstrap over windows [{ci['ci_low_%']:.1f}, {ci['ci_high_%']:.1f}]. "
              "Honest caveat: on the development windows the advantage is larger because they contain Christmas, where simple rules fail; outside the festive season it is about the same as on the hold-out.")

    # ---------------------------------------------------------------- 4 failures
    s = prs.slides.add_slide(blank)
    _background(s, SOFT)
    _title(s, "It misses bank holidays and days when the whole network behaves oddly")
    s.shapes.add_picture(str(FIGURES / "18_network_total_actual_vs_forecast.png"), Inches(1.15), Inches(1.55), height=Inches(3.6))
    xmas = f["christmas_day_forecast_over_actual"]
    odd = ", ".join(d["unexplained_low_days"])
    fails = [
        (f"{xmas:.1f}x", "Christmas Day 1997: forecast vs actual demand (few ATMs withdraw, and the data hold only two Christmases)"),
        (f"{ev['bank holiday']:.0f}% vs {ev['ordinary day']:.0f}%", "error on bank holidays vs ordinary days"),
        (f"{s_all:.1f}% -> {s_clean:.1f}%", f"hold-out error with and without the {len(d['unexplained_low_days'])} days with no calendar reason ({odd})"),
    ]
    for i, (big, label) in enumerate(fails):
        x = 0.5 + i * 4.15
        _rect(s, x, 5.3, 3.95, 1.75, WHITE)
        _rect(s, x, 5.3, 0.08, 1.75, RED)
        _text(s, x + 0.2, 5.35, 3.65, 0.7, big, size=28, bold=True, colour=RED)
        _text(s, x + 0.2, 6.05, 3.65, 1.0, label, size=12, colour=TEXT)
    _notes(s, f"Chart: average relative demand per ATM per day; orange lines = days flagged by the data-quality check as network-wide low demand without a bank holiday. Event WAPE: {ev.to_dict()}. "
              f"Christmas Day 1997 forecast/actual (sum over ATMs) = {xmas:.2f}. See docs/error_analysis.md and docs/data_quality (reports/data_quality_report.md).")

    # ---------------------------------------------------------------- 5 recommendation
    s = prs.slides.add_slide(blank)
    _background(s, SOFT)
    _title(s, f"Recommendation: plan weekly cash with the boosting forecast plus a buffer ({idle_cut:.0f}% less idle cash)")
    models5 = sorted([m for m in MODEL_ORDER if m != "naive"], key=lambda m: idle[m])
    data = CategoryChartData()
    data.categories = [DISPLAY_NAMES[m] for m in models5]
    data.add_series("Idle cash, % of demand", [round(idle[m], 1) for m in models5])
    frame = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.65), Inches(6.9), Inches(4.5), data)
    chart = frame.chart
    chart.has_legend = False
    chart.has_title = True
    chart.chart_title.text_frame.text = "Idle cash needed for a 5% stock-out rate (% of demand)"
    chart.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    chart.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    chart.category_axis.reverse_order = True
    chart.category_axis.tick_labels.font.size = Pt(13)
    chart.value_axis.visible = False
    chart.value_axis.has_major_gridlines = False
    plot = chart.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = '0.0"%"', False
    plot.data_labels.font.size = Pt(13)
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, m in enumerate(models5):
        point = plot.series[0].points[i]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = AMBER if m == best else MID
    _text(s, 0.6, 6.2, 6.8, 0.8, f"Weekly refills on the hold-out, buffers from past errors of the development windows. Lower = less cash tied up for the same service.", size=12, colour=MUTED)
    recs = [
        f"Order cash from the gradient-boosting forecast plus a buffer: the 95th percentile of past weekly errors is +{buf['buffer_week_A_%']:.0f}% for the first week and +{buf['buffer_week_B_%']:.0f}% for the second.",
        f"Keep the 4-week average as the fallback and sanity check ({float(_row(hold, BASELINE, '1-14')['WAPE_%']):.1f}% error on the hold-out).",
        "Review bank-holiday weeks by hand: Christmas, Easter and the days around them are the weakest spot.",
        "Run the weekly monitoring report; ask the data owner about days when almost all ATMs drop at once.",
    ]
    _bullets(s, 7.8, 1.7, 5.0, 5.2, recs, size=16, space=14)
    _notes(s, f"Idle cash at a 5% stock-out rate (docs/cash_simulation.md): {idle}. Buffers: reports/tables/cash_simulation.csv (q=0.95). "
              "Limits: weekly independent refills, no lead time, observed withdrawals = demand; hold-out has only 4 windows.")

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)
    return output


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.slides", description="Write the 5-slide deck.")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    print(f"Deck written to {build_deck(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
