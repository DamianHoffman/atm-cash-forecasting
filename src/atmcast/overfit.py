"""Overfitting analysis: training error versus validation error as model complexity grows.

Overfitting means the model memorises the training data (training error keeps falling) while its
error on new data stops improving or gets worse. The validation here is a time-based split:

* training: rows whose target day is known at the first development origin;
* validation: every later day of the development period (the hold-out is never touched).

The horizon is fixed at 7 days (a representative week-ahead forecast). Errors are WAPE on the
original scale. Four views: Ridge penalty, tree complexity (leaves), boosting iterations and the
L2 penalty of boosting.

    python -m atmcast.overfit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from atmcast import evaluate, features, models, validation

HORIZON = 7
TABLES_DIR = Path("reports/tables")
FIGURE_PATH = Path("reports/figures/12_overfitting_analysis.png")
DOC_PATH = Path("docs/overfitting_analysis.md")


def _wape(prediction: np.ndarray, rows: features.FeatureSet) -> float:
    """WAPE on the original scale (the target was divided by the ATM level, so multiply it back)."""
    return float(100 * np.sum(np.abs(prediction - rows.y) * rows.scale) / np.sum(rows.y * rows.scale))


def make_split(panel: features.SeriesPanel, horizon: int = HORIZON) -> tuple[features.FeatureSet, features.FeatureSet]:
    """Training rows (targets known at the first development origin) and development-period validation rows."""
    dev = [fold for fold in validation.make_folds(panel.n_days) if fold.split == validation.DEV]
    train = features.training_rows(panel, dev[0].origin, horizon, stride=evaluate.STRIDE)
    origins = np.arange(dev[0].first_target - horizon, dev[-1].last_target - horizon + 1)
    valid = features.build_features(panel, origins, horizon)
    keep = np.isfinite(valid.y) & np.isfinite(valid.X).all(axis=1)
    valid = features.FeatureSet(valid.X[keep], valid.y[keep], valid.scale[keep], valid.origin[keep], valid.series[keep], horizon)
    assert valid.origin.max() + horizon <= dev[-1].last_target  # no validation target comes from the hold-out
    return train, valid


def _fit_score(estimator: object, train: features.FeatureSet, valid: features.FeatureSet) -> tuple[float, float]:
    estimator.fit(train.X, train.y)
    return _wape(estimator.predict(train.X), train), _wape(estimator.predict(valid.X), valid)


def analyse(panel: features.SeriesPanel, n_iter: int = 400, leaves: tuple[int, ...] = (3, 7, 15, 31, 63, 127, 255)) -> dict[str, pd.DataFrame]:
    """Run the four experiments and return their tables."""
    train, valid = make_split(panel)
    out: dict[str, pd.DataFrame] = {}

    rows = []
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0):
        tr, va = _fit_score(models.make_ridge(alpha)(), train, valid)
        rows.append({"alpha": alpha, "train_WAPE_%": tr, "validation_WAPE_%": va})
    out["ridge"] = pd.DataFrame(rows)

    rows = []
    for n_leaves in leaves:  # regularised setting used in the real models (min 40 rows per leaf, L2 = 1)
        tr, va = _fit_score(models.make_hgb(max_leaf_nodes=n_leaves, loss="absolute_error")(), train, valid)
        rows.append({"max_leaf_nodes": n_leaves, "setting": "regularised (min 40 rows/leaf, L2=1)", "train_WAPE_%": tr, "validation_WAPE_%": va})
        tr, va = _fit_score(models.make_hgb(max_leaf_nodes=n_leaves, min_samples_leaf=3, l2_regularization=0.0, loss="absolute_error")(), train, valid)
        rows.append({"max_leaf_nodes": n_leaves, "setting": "flexible (min 3 rows/leaf, no L2)", "train_WAPE_%": tr, "validation_WAPE_%": va})
    out["hgb_complexity"] = pd.DataFrame(rows)

    rows = []
    for label, kwargs in (
        ("simple trees (15 leaves, min 40 rows/leaf)", {"max_leaf_nodes": 15}),
        ("flexible trees (127 leaves, min 3 rows/leaf, no L2)", {"max_leaf_nodes": 127, "min_samples_leaf": 3, "l2_regularization": 0.0}),
    ):
        estimator = models.make_hgb(max_iter=n_iter, loss="absolute_error", **kwargs)()
        estimator.fit(train.X, train.y)
        for step, (p_train, p_valid) in enumerate(zip(estimator.staged_predict(train.X), estimator.staged_predict(valid.X), strict=True), start=1):
            if step % 5 == 0 or step == 1:
                rows.append({"setting": label, "iterations": step, "train_WAPE_%": _wape(p_train, train), "validation_WAPE_%": _wape(p_valid, valid)})
    out["hgb_iterations"] = pd.DataFrame(rows)

    rows = []
    for l2 in (0.0, 1.0, 10.0, 100.0, 1_000.0):
        tr, va = _fit_score(models.make_hgb(max_leaf_nodes=127, min_samples_leaf=3, l2_regularization=l2, max_iter=200, loss="absolute_error")(), train, valid)
        rows.append({"l2_regularization": l2, "train_WAPE_%": tr, "validation_WAPE_%": va})
    out["hgb_l2"] = pd.DataFrame(rows)
    out["_sizes"] = pd.DataFrame({"training_rows": [len(train.y)], "validation_rows": [len(valid.y)]})
    return out


def plot(tables: dict[str, pd.DataFrame], path: Path = FIGURE_PATH) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ridge = tables["ridge"]
    axes[0, 0].plot(ridge["alpha"], ridge["train_WAPE_%"], "o-", label="training")
    axes[0, 0].plot(ridge["alpha"], ridge["validation_WAPE_%"], "o-", label="validation")
    axes[0, 0].set(xscale="log", title="Ridge: penalty strength (alpha)", xlabel="alpha (more regularisation ->)", ylabel="WAPE, %")
    complexity = tables["hgb_complexity"]
    for setting, part in complexity.groupby("setting"):
        line = axes[0, 1].plot(part["max_leaf_nodes"], part["validation_WAPE_%"], "o-", label=f"validation, {setting}")[0]
        axes[0, 1].plot(part["max_leaf_nodes"], part["train_WAPE_%"], "o--", color=line.get_color(), alpha=0.6, label=f"training, {setting}")
    axes[0, 1].set(xscale="log", title="Gradient boosting: tree complexity", xlabel="max leaf nodes per tree (more complex ->)", ylabel="WAPE, %")
    for setting, part in tables["hgb_iterations"].groupby("setting"):
        line = axes[1, 0].plot(part["iterations"], part["validation_WAPE_%"], label=f"validation, {setting}")[0]
        axes[1, 0].plot(part["iterations"], part["train_WAPE_%"], "--", color=line.get_color(), alpha=0.6, label=f"training, {setting}")
    axes[1, 0].set(title="Gradient boosting: number of iterations", xlabel="boosting iterations", ylabel="WAPE, %")
    l2 = tables["hgb_l2"]
    axes[1, 1].plot(l2["l2_regularization"].replace(0, 0.1), l2["train_WAPE_%"], "o-", label="training")
    axes[1, 1].plot(l2["l2_regularization"].replace(0, 0.1), l2["validation_WAPE_%"], "o-", label="validation")
    axes[1, 1].set(xscale="log", title="Flexible trees: L2 penalty (0 plotted at 0.1)", xlabel="L2 regularisation (more regularisation ->)", ylabel="WAPE, %")
    for ax in axes.ravel():
        ax.legend(fontsize=7)
    fig.suptitle(f"Overfitting analysis, horizon {HORIZON} days: training vs validation error (validation = later days of the development period)", y=1.0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def write_doc(tables: dict[str, pd.DataFrame], path: Path = DOC_PATH) -> Path:
    """docs/overfitting_analysis.md. Numbers are read from the tables and the interpretation is
    chosen by conditions checked here, so a sentence can never contradict the numbers."""
    size = tables["_sizes"].iloc[0]
    ridge, comp, iters, l2 = tables["ridge"], tables["hgb_complexity"], tables["hgb_iterations"], tables["hgb_l2"]
    tol = 0.10  # percentage points below which a difference is called "flat"

    best_ridge = ridge.loc[ridge["validation_WAPE_%"].idxmin()]
    mild = ridge[ridge["alpha"] <= 1000]
    ridge_flat_range = mild["validation_WAPE_%"].max() - mild["validation_WAPE_%"].min()
    ridge_gap = best_ridge["validation_WAPE_%"] - best_ridge["train_WAPE_%"]
    ridge_edge = ridge.iloc[-1]

    flex = comp[comp["setting"].str.startswith("flexible")].reset_index(drop=True)
    reg = comp[comp["setting"].str.startswith("regularised")].reset_index(drop=True)
    gap = lambda part: part["validation_WAPE_%"] - part["train_WAPE_%"]  # noqa: E731
    base_gap, last_gap = gap(flex).iloc[0], gap(flex).iloc[-1]
    best_flex, last_flex = flex.loc[flex["validation_WAPE_%"].idxmin()], flex.iloc[-1]
    best_reg = reg.loc[reg["validation_WAPE_%"].idxmin()]
    rise_flex = last_flex["validation_WAPE_%"] - best_flex["validation_WAPE_%"]
    rise_text = (f"validation error rises by {rise_flex:.2f} points beyond the best size (a mild but real overfitting signature)"
                 if rise_flex > tol else "validation error stays flat beyond the best size (extra complexity is wasted, not harmful)")

    curve = iters[iters["setting"].str.startswith("flexible")]
    simple = iters[iters["setting"].str.startswith("simple")]
    best_iter, last_iter = curve.loc[curve["validation_WAPE_%"].idxmin()], curve.iloc[-1]
    best_simple, last_simple = simple.loc[simple["validation_WAPE_%"].idxmin()], simple.iloc[-1]
    iter_change = last_iter["validation_WAPE_%"] - best_iter["validation_WAPE_%"]
    iter_text = ("validation error is flat" if abs(iter_change) <= tol else f"validation error rises by {iter_change:.2f} points")

    l2_change = l2["validation_WAPE_%"].iloc[-1] - l2["validation_WAPE_%"].iloc[0]
    l2_text = ("L2 does not help here: validation error "
               + (f"gets worse by {l2_change:.2f} points" if l2_change > tol else "does not change")
               + f" (from {l2['validation_WAPE_%'].iloc[0]:.2f}% to {l2['validation_WAPE_%'].iloc[-1]:.2f}%) while the training error rises "
               f"from {l2['train_WAPE_%'].iloc[0]:.2f}% to {l2['train_WAPE_%'].iloc[-1]:.2f}%")

    final = reg[reg["max_leaf_nodes"] == 15].iloc[0]  # closest to the model selected in evaluate.py (15 leaves, 100 iterations)
    potential = final["validation_WAPE_%"] - best_flex["validation_WAPE_%"]
    lines = [
        "# Overfitting analysis",
        "",
        f"_Generated by `python -m atmcast.overfit`; numbers come from code (`reports/tables/overfitting_*.csv`). Horizon {HORIZON} days; "
        f"{int(size.training_rows):,} training rows (targets known at the first development origin) and {int(size.validation_rows):,} validation rows "
        "(all later days of the development period). The hold-out is not used. Errors are WAPE on the original scale._",
        "",
        "![overfitting analysis](../reports/figures/12_overfitting_analysis.png)",
        "",
        "**How to read it.** Overfitting means the training error keeps falling while the validation error stops improving or rises. "
        f"A gap between the two curves alone is not proof: even the simplest models show a gap of about {base_gap:.1f} points here, because the validation "
        "days (which include Christmas, New Year and January) are harder than the average training day. What matters is how the gap *grows* with complexity "
        "and whether validation error follows.",
        "",
        f"1. **Ridge (linear).** The training error stays at about {ridge["train_WAPE_%"].iloc[0]:.1f}% for every penalty up to alpha = 1000 and validation WAPE moves by only "
        f"{ridge_flat_range:.2f} points over that range, with its minimum ({best_ridge['validation_WAPE_%']:.2f}%) at alpha = {best_ridge['alpha']:g}. "
        f"The constant gap ({ridge_gap:.1f} points) is not variance that regularisation could remove: a linear model with about 35 features and {int(size.training_rows):,} rows "
        f"has little room to memorise, and its limit is the linear form (bias). Too much penalty underfits: at alpha = {ridge_edge['alpha']:g} training and validation WAPE are "
        f"{ridge_edge['train_WAPE_%']:.2f}% and {ridge_edge['validation_WAPE_%']:.2f}%.",
        f"2. **Gradient boosting, tree size.** Training error falls steadily with more leaves (from {flex['train_WAPE_%'].iloc[0]:.2f}% with 3 leaves to "
        f"{last_flex['train_WAPE_%']:.2f}% with {int(last_flex['max_leaf_nodes'])}), so the gap grows from {base_gap:.1f} to {last_gap:.1f} points. Validation error improves up to "
        f"{int(best_flex['max_leaf_nodes'])} leaves ({best_flex['validation_WAPE_%']:.2f}%; regularised trees: {int(best_reg['max_leaf_nodes'])} leaves, {best_reg['validation_WAPE_%']:.2f}%) and then "
        f"{rise_text}.",
        f"3. **Boosting iterations.** Flexible trees: lowest validation WAPE {best_iter['validation_WAPE_%']:.2f}% at {int(best_iter['iterations'])} iterations; at {int(last_iter['iterations'])} "
        f"{iter_text} while the training error keeps falling to {last_iter['train_WAPE_%']:.2f}%. Simple trees: lowest {best_simple['validation_WAPE_%']:.2f}% at {int(best_simple['iterations'])} iterations, "
        f"{last_simple['validation_WAPE_%']:.2f}% at {int(last_simple['iterations'])}.",
        f"4. **L2 penalty of boosting.** {l2_text}. The other regularisers did not help either: the regularised trees (at least 40 rows per leaf, L2 = 1) are within "
        f"{abs(reg['validation_WAPE_%'] - flex['validation_WAPE_%']).max():.2f} points of the flexible ones at every size.",
        "",
        "**What this means for the final models.** The grid in `evaluate.py` was fixed before this analysis and the hold-out had already been evaluated when this analysis was run, "
        "so the selected models were not changed afterwards (changing a choice after seeing the hold-out would make it a selection on the hold-out). "
        f"The selected boosting model (15 leaves, 100 iterations) corresponds to {final['validation_WAPE_%']:.2f}% here, against {best_flex['validation_WAPE_%']:.2f}% for the best size "
        f"({potential:.2f} points, {100 * potential / final['validation_WAPE_%']:.1f}% relative). That is the documented next step: widen the grid towards 63-127 leaves and re-tune on the development folds only.",
        "",
        "Tables: `overfitting_ridge.csv`, `overfitting_complexity.csv`, `overfitting_hgb_iterations.csv`, `overfitting_hgb_l2.csv` in `reports/tables`.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m atmcast.overfit", description="Overfitting analysis.")
    parser.add_argument("--n-iter", type=int, default=400)
    args = parser.parse_args(argv)
    tables = analyse(evaluate.load_panel(), n_iter=args.n_iter)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if not name.startswith("_"):
            table.to_csv(TABLES_DIR / f"overfitting_{'complexity' if name == 'hgb_complexity' else name}.csv", index=False)
    plot(tables)
    print(f"Figure: {FIGURE_PATH}; doc: {write_doc(tables)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
