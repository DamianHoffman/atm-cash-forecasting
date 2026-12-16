"""One command for the whole pipeline: ``python -m atmcast <step>``.

Steps (in the order ``all`` runs them):

    data       download the data (official file, or the TSPred copy if Zenodo is unreachable)
    db         build the SQLite database and run the SQL data-quality checks
    quality    write reports/data_quality_report.md
    eda        charts and docs/eda_findings.md
    evaluate   tune on the development windows, evaluate on the hold-out, write the result tables
    overfit    overfitting analysis
    analyze    error analysis
    simulate   cash-planning simulation
    monitor    monitoring report for the last evaluated day
    findings   docs/findings_log.md
    report     Excel workbook, 5-slide deck, business summary
    powerbi    CSV export for Power BI
    summary    results_summary.md
    smoke      tiny end-to-end run on 8 ATMs (used by CI)

``python -m atmcast evaluate --budget 200`` stops starting new tasks after 200 seconds and can be
repeated (finished work is cached), which is handy on small machines.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from atmcast import (business_summary, db, eda, error_analysis, evaluate, excel_report, export_powerbi, facts, findings, loader, monitor, overfit,
                     quality, results_summary, simulate, slides, validation)


def _evaluate(args: argparse.Namespace) -> int:
    extra = ["--budget", str(args.budget)] if args.budget else []
    for step in ("tune", "holdout"):
        code = evaluate.main([step, *extra])
        if code:
            print(f"Step '{step}' is not finished: run the same command again.")
            return code
    return evaluate.main(["collect"])


def _monitor(args: argparse.Namespace) -> int:
    archive = monitor.load_archive()
    day = args.date or archive["target_date"].max().date().isoformat()
    return monitor.main(["--date", day, "--model", facts.best_model()])


def _report(args: argparse.Namespace) -> int:
    for module in (excel_report, slides, business_summary):
        module.main([])
    return 0


STEPS: dict[str, Callable[[argparse.Namespace], int]] = {
    "data": lambda a: loader.main(["download"]),
    "db": lambda a: db.main(["build"]),
    "quality": lambda a: quality.main([]),
    "eda": lambda a: eda.main([]),
    "evaluate": _evaluate,
    "overfit": lambda a: overfit.main([]),
    "analyze": lambda a: error_analysis.main([]),
    "simulate": lambda a: simulate.main([]),
    "monitor": _monitor,
    "findings": lambda a: findings.main([]),
    "report": _report,
    "powerbi": lambda a: export_powerbi.main([]),
    "summary": lambda a: results_summary.main([]),
    "smoke": lambda a: (evaluate.main(["smoke"])),
}
ALL_ORDER = ["data", "db", "quality", "eda", "evaluate", "overfit", "analyze", "simulate", "monitor", "findings", "report", "powerbi", "summary"]


def main(argv: list[str] | None = None) -> int:
    """Run one step, or all of them."""
    parser = argparse.ArgumentParser(prog="python -m atmcast", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument("--budget", type=float, default=None, help="evaluate: stop starting new tasks after this many seconds")
    parser.add_argument("--date", default=None, help="monitor: the day to report on (default: last evaluated day)")
    args = parser.parse_args(argv)
    order = ALL_ORDER if args.step == "all" else [args.step]
    for step in order:
        print(f"\n=== {step} ===", flush=True)
        code = STEPS[step](args)
        if code:
            print(f"Step '{step}' returned {code}; stopping.", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
