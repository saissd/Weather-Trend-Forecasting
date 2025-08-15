# Weather Trend Forecasting — Advanced (Stand-out Version)

**Unique features:**
- Probabilistic forecasts (P10/P50/P90) with quantile GBM
- Change-point detection (ruptures)
- Heatwaves & extreme precipitation detectors
- Optional MLflow logging, Makefile, pre-commit
- Streamlit dashboard for interactive exploration

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# Place dataset here:
#   ./data/GlobalWeatherRepository.csv

# Run advanced pipeline
python run_analysis.py --data ./data/GlobalWeatherRepository.csv --out ./outputs --city "Manama"

# Optional MLflow logging
python run_analysis.py --data ./data/GlobalWeatherRepository.csv --out ./outputs --city "Manama" --mlflow

# Streamlit dashboard
streamlit run streamlit_insights.py
```
