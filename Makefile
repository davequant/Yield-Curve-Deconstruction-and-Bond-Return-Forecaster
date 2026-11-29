# One-command entry points. `make all` sets everything up and reproduces the study.
PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: all setup data forecast report ledger app notebook web test lint clean

all: setup data forecast report    ## setup + download + all forecasts + report

$(BIN)/ycbr:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev,app]"

setup: $(BIN)/ycbr                 ## create .venv and install the package

data: setup                        ## download GSW, ACM, FRED, FRED-MD (all vintages) and ETF prices into data/
	$(BIN)/ycbr download

forecast: setup                    ## out-of-sample race, revised-data runs and seed checks (about 20 min on 4 cores)
	$(BIN)/ycbr forecast

report: setup                      ## scores, strategies, replications, bootstrap -> reports/ and RESULTS.md
	$(BIN)/ycbr report

ledger: setup                      ## append this month's forecasts to reports/ledger.csv and print them
	$(BIN)/ycbr ledger

app: setup                         ## Streamlit app at http://localhost:8501
	$(BIN)/ycbr app

notebook: setup                    ## re-run the research notebook in place
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace notebooks/research_walkthrough.ipynb

web: setup                         ## static results page -> web/build/index.html at http://localhost:8000
	$(BIN)/python scripts/build_results_page.py web/build/index.html
	cd web/build && ../../$(BIN)/python -m http.server 8000

test: setup                        ## offline unit tests, including look-ahead tests
	$(BIN)/pytest

lint: setup
	$(BIN)/ruff check src tests scripts views streamlit_app.py

clean:
	rm -rf $(VENV) build *.egg-info
