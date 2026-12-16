# ATMOS: ATM cash demand forecasting and monitoring

Forecast the daily cash withdrawals of every ATM **14 days ahead** (7 days are reported too), evaluate the forecasts honestly (no data leakage, a hold-out that never influenced a choice), investigate where and why they fail, and monitor the forecasting process. Python, SQL (SQLite), pandas, scikit-learn, statsmodels; reports in Markdown, Excel and PowerPoint.

## Results at a glance

<!-- results:start -->

Hold-out = the last 56 days (1998-03-23 to 1998-05-17, 4 windows of 14 days x 111 ATMs, 6,216 forecasts per model). Models and settings were chosen on the 12 earlier development windows only. Best model on the development windows: **hgb_direct**.

| model                | days ahead   |   n_forecasts |   MAE |   RMSE |   MASE |   WAPE_% |   bias_% |
|:---------------------|:-------------|--------------:|------:|-------:|-------:|---------:|---------:|
| naive                | 1-14         |          6216 |  7.98 |  11.32 |   1.84 |    41.02 |   -27.05 |
| seasonal_naive_7     | 1-14         |          6216 |  4.49 |   6.54 |   1.05 |    23.07 |     2.56 |
| mean_same_weekday_4w | 1-14         |          6216 |  3.87 |   5.81 |   0.90 |    19.89 |    -1.20 |
| ets_holt_winters     | 1-14         |          6216 |  3.69 |   5.58 |   0.86 |    18.96 |    -0.70 |
| ridge_direct         | 1-14         |          6216 |  3.76 |   5.65 |   0.88 |    19.33 |    -1.91 |
| hgb_direct           | 1-14         |          6216 |  3.54 |   5.55 |   0.82 |    18.18 |     0.44 |
| naive                | 1-7          |          3108 |  7.71 |  11.11 |   1.77 |    41.05 |   -24.50 |
| seasonal_naive_7     | 1-7          |          3108 |  4.80 |   7.18 |   1.12 |    25.55 |     6.13 |
| mean_same_weekday_4w | 1-7          |          3108 |  4.30 |   6.68 |   1.00 |    22.89 |     2.25 |
| ets_holt_winters     | 1-7          |          3108 |  3.96 |   6.20 |   0.92 |    21.09 |     2.76 |
| ridge_direct         | 1-7          |          3108 |  4.05 |   6.30 |   0.94 |    21.56 |     0.03 |
| hgb_direct           | 1-7          |          3108 |  4.02 |   6.47 |   0.93 |    21.38 |     3.39 |

- `hgb_direct` vs `seasonal_naive_7` (days 1-14): WAPE 21.2% lower, MASE 21.6% lower. Vs the stronger `mean_same_weekday_4w`: WAPE 8.6% lower. Vs Holt-Winters: 4.1% lower.
- The advantage over `mean_same_weekday_4w` is 38% in the festive season of the development period but only 9% on its other days and 9% on the hold-out: simple rules are hard to beat outside holidays.
- Weekly cash refills (simulation): to reach a 5% stock-out rate `hgb_direct` needs 21.4% of demand as idle cash, `seasonal_naive_7` needs 34.1% and `mean_same_weekday_4w` 26.5%.
- Data of this run: `tspred-github`. 111 ATMs x 791 days = 87,801 rows; 1,673 missing values (1.91%).

Checksums of the data files: `nn5_daily_dataset_with_missing_values.zip` md5 `2529489455b2d9f730fbb3c65d39df88`; `NN5.A.rda` SHA-256 `1244b35a2dbfdfaf7f523a6386d889435d4c1eb37659cdabd71ef41e4b58cc25`; `NN5.A.cont.rda` SHA-256 `a24e717b2439a7351b7d630e7a562ed41d91ba65e6bc339ec6bca35d603b65d7`.

<!-- results:end -->

Detailed documents: [error analysis](docs/error_analysis.md), [overfitting analysis](docs/overfitting_analysis.md), [cash simulation](docs/cash_simulation.md), [EDA findings](docs/eda_findings.md), [data-quality report](reports/data_quality_report.md), [findings log](docs/findings_log.md), [business summary](reports/business_summary.md), [results summary](results_summary.md).

## The data, its limits and a leakage trap

- **Dataset:** NN5 daily dataset, 111 ATMs, daily cash withdrawals (competition data from the UK). The intended source is the Monash Time Series Forecasting Repository, Zenodo record [4656110](https://zenodo.org/records/4656110) (`nn5_daily_dataset_with_missing_values.zip`, CC BY 4.0, in `.tsf` format, `?` = missing). The loader verifies the md5 printed on that page.
- **Fallback source (read this).** Zenodo was not reachable from the environment in which the reported numbers were computed. `python -m atmcast.loader download` therefore falls back to the *same competition data* as distributed in the R package TSPred (GitHub, pinned commit, SHA-256 verified; training days + the 56 continuation days = 791 days). The files contain no dates; day 1 is taken as 1996-03-18 (the Monash header), and `quality.py` checks that this is right (25 December is the quietest day of the year; Monday bank holidays are busy). `python -m atmcast.loader compare-sources` compares both sources cell by cell; the CI job `verify-sources` runs it where Zenodo is reachable. Until it has passed, treat the data as "NN5 competition data", not as "the Monash file".
- **Limitation: the data are from the 1990s** (1996-03-18 to 1998-05-17, UK). Payment habits, ATM networks and holidays have changed; the project demonstrates a method, not today's accuracy.
- **Why not the "without missing values" version** (Zenodo record [4656117](https://zenodo.org/records/4656117))? Its gaps are filled with the median of the same weekday computed over the *whole* series, i.e. with values from the future of the missing day. A backtest on such data is leaky: the model would see information that did not exist at the forecast date. Tiny example (not NN5 data): Mondays 100, 110, [missing], 150, 160 - the whole-series median is 130, but on the day of the gap only 100 and 110 were known (median 105). Here missing values stay missing in the database and are filled **only from earlier days** (`features.impute_past_only`); a test proves that changing later values cannot change a filled value.

## What the pipeline does

```
data -> db (SQLite + calendar + SQL quality checks) -> eda -> evaluate (tune on development windows, then hold-out)
     -> overfit / analyze (error analysis) -> simulate (cash) -> monitor -> findings -> report (Excel, PowerPoint, business summary) -> summary
```

Run any step with `python -m atmcast <step>`; `python -m atmcast all` runs everything (`make all` does the same).

## Method

**Data preparation and SQL.** The long table is loaded into SQLite (`db/atmos.sqlite`): `atm_daily`, `calendar` (weekday, weekend, day of month, month end, payday window, England bank holiday flag and name from the `holidays` package, day before/after a holiday), `data_quality_issues`, `dataset_info`. The SQL in `sql/` does the missing-day detection (recursive date grid), the joins with the calendar, `GROUP BY` aggregations, window functions (rolling means, a seasonally aware z-score, a median/MAD robust z-score, level shifts) and reporting views. Every issue is stored with the decision taken ([data-quality report](reports/data_quality_report.md)). Assumptions: England holidays (the data are UK; the package is checked against an independent list of the 19 real bank holidays of the period); payday window = last 3 + first 2 days of a month, fixed before looking at the data.

**Features** (`features.py`), for origin *t* (last known day) and horizon *h*: lags of the last 7 days, the last four values of the same weekday as the target day that were known at *t*, rolling mean/std, the share of zeros and missing days, the ATM's scale (trailing 28-day mean, used to divide all values), and the calendar of the target day *t + h*. Nothing after *t* is used.

**Models** (`models.py`): naive, seasonal naive (7 days), mean of the same weekday over the last 4 weeks, Holt-Winters/ETS (statsmodels; additive weekly seasonality, with and without damped trend), and one *global* Ridge and one *global* HistGradientBoosting model for all ATMs.

**Multi-step strategy: direct.** One model per horizon *h* = 1..14 ("given what I know today, what will this ATM withdraw *h* days from now?"). A recursive model (one-step model fed with its own predictions) lets errors compound over 14 steps and needs predicted values as inputs; the direct strategy avoids both, each horizon can use its own relevant lag (the same weekday one or two weeks back), and the target-day calendar is known in advance.

**Validation without leakage** (`validation.py`): rolling-origin (walk-forward) evaluation over the last 16 windows of 14 days, expanding training window, no shuffling. The first 12 windows are *development* windows (model choice, tuning); the last 4 (56 days, the original NN5 test period) are the **final hold-out**: settings are chosen first, only the chosen models are run on it (the code asserts that losing candidates never touch it), and the post-hoc analyses did not change any choice. Tests (`tests/`) prove: features for day *t* do not change when future values are modified (several horizons), imputation uses only the past, training targets always precede the test window, corrupting the hold-out period changes neither the tuning result nor the development forecasts, and no model's forecast moves when the future is corrupted.

**Metrics** (`metrics.py`): MAE, RMSE, MASE (scaled by the in-sample seasonal-naive MAE, lag 7), WAPE and bias. No plain MAPE: it explodes when an actual is close to zero (and ATMs have zero-withdrawal days).

## Findings and honest caveats

- Gradient boosting is the best model on both the development and hold-out windows, but **the margin over simple rules is modest outside holidays**; the large development gain comes from the festive season.
- Errors are dominated by network-wide events: bank holidays and two days on which almost all ATMs dropped at once without a calendar reason (found during the error analysis; an SQL check and a monitoring flag were added).
- The hold-out has only 4 windows; uncertainty is quantified by bootstrap intervals over ATMs and over windows ([error analysis](docs/error_analysis.md)).
- The overfitting analysis shows a large train-validation gap for flexible trees with almost no benefit; a wider grid for the boosting model is a documented next step that was deliberately *not* applied after the hold-out had been seen.

## Reproduce it

Tested on Linux (Ubuntu 24.04, Python 3.12.3). The pinned `requirements.txt` has Windows wheels for Python 3.12 to 3.15 (checked on PyPI); the Windows commands below were not run by the author.

```bash
git clone <this repository> && cd ATMOS
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt && python -m pip install -e .
make test        # unit tests
make data db     # data (official file, or the TSPred copy if Zenodo is unreachable) + SQLite + SQL quality checks
make smoke       # about a minute: 8 ATMs, 3 windows
make evaluate    # tuning + hold-out; about 25 minutes on one CPU core (finished tasks are cached in reports/cache)
make analyze report summary
```

Windows (PowerShell): `py -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, the two `pip install` lines above, then `python -m atmcast data`, `python -m atmcast db`, `python -m atmcast evaluate`, `python -m atmcast analyze`... (see `python -m atmcast --help`).

Fixed seeds everywhere (gradient boosting `random_state=0`, bootstrap `default_rng(0)`). Reproducibility check: four evaluation tasks (one per model family) re-run in a fresh process gave forecasts identical to the stored ones, bit for bit. Dependencies are pinned (`requirements.in` = what we ask for, `requirements.txt` = lock generated with `uv pip compile`, ignoring releases younger than 14 days).

## Tests and CI

`make test` runs the test-suite (leakage, metrics, SQL checks, models, validation, monitoring, simulation, report builders). `.github/workflows/ci.yml` runs the tests on Python 3.12 and 3.14, downloads the pinned TSPred copy, builds the database and runs the smoke evaluation; the separate, non-blocking job `verify-sources` downloads the official Zenodo file too and compares the two sources (the parser for the official `.tsf` file was tested on synthetic files in the same format, but has not yet been run on the real file, so this job is its first real test). `fetch-data.yml` is a manual helper that downloads the official file on a GitHub runner (useful if Zenodo is blocked locally).

## Repository layout

```
README.md  Makefile  requirements.in  requirements.txt  pyproject.toml  results_summary.md
sql/       schema.sql  views.sql  quality_checks.sql
src/atmcast/  loader calendar_features db quality eda features models metrics validation evaluate overfit
              error_analysis monitor simulate findings excel_report slides business_summary results_summary
              export_powerbi facts readme_block cli
tests/     pytest suite          db/ data/ (generated, not committed)
reports/   figures  tables  monitoring  business_summary.md  atmos_forecast_accuracy.xlsx  atmos_cash_forecasting.pptx
docs/      data_dictionary  decisions  findings_log  error_analysis  overfitting_analysis  cash_simulation
           eda_findings  powerbi_spec  power_automate_spec  ai_usage  prompts/
```

## Limitations

1990s UK data; a 56-day hold-out; weekly independent refills in the cash simulation; Holt-Winters fitted per ATM without holiday information; the monitoring thresholds are conventions to be calibrated; real demand is censored when an ATM runs out of cash (not visible in withdrawals).

## Attribution, licence, AI use

Data: Godahewa et al., Monash Time Series Forecasting Repository, NN5 Daily Dataset (with Missing Values), Zenodo, DOI 10.5281/zenodo.4656110, CC BY 4.0; original NN5 competition data. Fallback copy: R package TSPred (Salles, Ogasawara). Code: MIT licence (see `LICENSE`). AI assistance is documented in [docs/ai_usage.md](docs/ai_usage.md).
