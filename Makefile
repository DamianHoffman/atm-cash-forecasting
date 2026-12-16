# Thin wrapper around `python -m atmcast <step>`; on Windows without make run the python commands directly.
PYTHON ?= python

.PHONY: setup data db test smoke evaluate analyze report summary all clean

setup:      ## install the pinned dependencies and the package
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

data:       ## download the data (official file; falls back to the TSPred copy if Zenodo is unreachable)
	$(PYTHON) -m atmcast data

db: data    ## build the SQLite database and run the SQL data-quality checks
	$(PYTHON) -m atmcast db

test:       ## run the test-suite and record the count
	$(PYTHON) -m pytest -q --junitxml=reports/tables/test_report.xml

smoke: db   ## tiny end-to-end evaluation on 8 ATMs (what CI runs)
	$(PYTHON) -m atmcast smoke

evaluate: db  ## tune, evaluate on the hold-out and write the result tables (about 25 minutes on one core)
	$(PYTHON) -m atmcast evaluate

analyze:    ## overfitting analysis, error analysis, cash simulation, monitoring report, findings log
	$(PYTHON) -m atmcast overfit
	$(PYTHON) -m atmcast analyze
	$(PYTHON) -m atmcast simulate
	$(PYTHON) -m atmcast monitor
	$(PYTHON) -m atmcast findings

report:     ## Excel workbook, 5-slide deck, business summary, Power BI export
	$(PYTHON) -m atmcast report
	$(PYTHON) -m atmcast powerbi

summary: test  ## results_summary.md from the computed tables
	$(PYTHON) -m atmcast summary

all: db     ## the whole pipeline
	$(PYTHON) -m atmcast all

clean:      ## remove generated outputs (keeps the raw data)
	rm -rf reports/cache reports/powerbi db/*.sqlite
