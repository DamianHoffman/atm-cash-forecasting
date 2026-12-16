"""Fill the results block of README.md (between the markers) from computed facts.

    python -m atmcast.readme_block
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from atmcast import loader
from atmcast.facts import BASELINE, DISPLAY_NAMES, MODEL_ORDER, SEASONAL, collect_facts

README = Path("README.md")
START, END = "<!-- results:start -->", "<!-- results:end -->"


def block() -> str:
    """Markdown for the results block."""
    f = collect_facts()
    best, hold, d, v = f["models"]["best"], f["models"]["holdout"], f["data"], f["validation"]
    ordered = hold.assign(order=hold["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}), h=hold["horizon_days"].map({"1-14": 0, "1-7": 1})).sort_values(["h", "order"])
    table = ordered.drop(columns=["order", "h"]).rename(columns={"horizon_days": "days ahead"})
    imp = f["improvement"]["holdout"]["1-14"]
    idle = f["cash"]["idle_at_5"]
    season = f["season"]
    lines = [
        f"Hold-out = the last 56 days ({v['spans']['holdout'][0]} to {v['spans']['holdout'][1]}, {v['n_holdout_origins']} windows of 14 days x {d['n_series']} ATMs, {v['scored_forecasts']['holdout']:,} forecasts per model). "
        f"Models and settings were chosen on the {v['n_dev_origins']} earlier development windows only. Best model on the development windows: **{best}**.",
        "",
        table.to_markdown(index=False, floatfmt=".2f"),
        "",
        f"- `{best}` vs `{SEASONAL}` (days 1-14): WAPE {imp['seasonal']['WAPE']:.1f}% lower, MASE {imp['seasonal']['MASE']:.1f}% lower. "
        f"Vs the stronger `{BASELINE}`: WAPE {imp['mean4']['WAPE']:.1f}% lower. Vs Holt-Winters: {imp['ets']['WAPE']:.1f}% lower.",
        f"- The advantage over `{BASELINE}` is {season.loc['development: festive season (15 Dec - 31 Jan)', 'gain_vs_mean4_%']:.0f}% in the festive season of the development period but only "
        f"{season.loc['development: other days', 'gain_vs_mean4_%']:.0f}% on its other days and {season.loc['hold-out', 'gain_vs_mean4_%']:.0f}% on the hold-out: simple rules are hard to beat outside holidays.",
        f"- Weekly cash refills (simulation): to reach a 5% stock-out rate `{best}` needs {idle[best]:.1f}% of demand as idle cash, `{SEASONAL}` needs {idle[SEASONAL]:.1f}% and `{BASELINE}` {idle[BASELINE]:.1f}%.",
        f"- Data of this run: `{d['source']}`. {d['n_series']} ATMs x {d['n_days']} days = {d['n_rows']:,} rows; {d['n_missing']:,} missing values ({d['pct_missing']:.2f}%).",
        "",
        "Checksums of the data files: " + f"`{loader.NN5_ZIP_NAME}` md5 `{loader.NN5_MD5}`; " + "; ".join(f"`{name}` SHA-256 `{digest}`" for name, digest in loader.TSPRED_FILES.items()) + ".",
    ]
    return "\n".join(lines)


def update(path: Path = README) -> Path:
    """Replace the text between the markers in ``path``."""
    text = path.read_text(encoding="utf-8")
    start, end = text.index(START) + len(START), text.index(END)
    path.write_text(text[:start] + "\n\n" + block() + "\n\n" + text[end:], encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    argparse.ArgumentParser(prog="python -m atmcast.readme_block", description=__doc__).parse_args(argv)
    print(f"Results block updated in {update()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
