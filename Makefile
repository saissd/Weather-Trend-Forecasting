PY=python
DATA=./data/GlobalWeatherRepository.csv
OUT=./outputs
CITY=Manama

.PHONY: setup run streamlit mlflow lint format precommit-install

setup:
	$(PY) -m venv .venv
	. .venv/Scripts/activate 2>/dev/null || . .venv/bin/activate; pip install -r requirements.txt

run:
	$(PY) run_analysis.py --data $(DATA) --out $(OUT) --city "$(CITY)"

streamlit:
	streamlit run streamlit_insights.py

mlflow:
	$(PY) run_analysis.py --data $(DATA) --out $(OUT) --city "$(CITY)" --mlflow

lint:
	ruff check . || true

format:
	black . || true

precommit-install:
	pre-commit install || true
