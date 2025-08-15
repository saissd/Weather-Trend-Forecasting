
# Weather Trend Forecasting — Global Weather Repository (Advanced)

**Author:** Sai Deshith  
**Data:** Kaggle Global Weather Repository  
**Time span:** 2024-05-16 → 2025-08-14  
**Cities:** 248 across 210 countries

---

**PM Accelerator mission:** Break down financial barriers and achieve educational fairness. Empower professionals to launch 1,000+ AI products and become the next generation of AI product leaders.

---

## 1. Data Cleaning
- Original shape: (88468, 41)
- After removing duplicate (country, city, timestamp) rows: 88468 rows
- Numeric missing values imputed with per-city median then global median.
- Parsed `last_updated` as datetime; created daily aggregates for EDA/modeling.

Top missing columns (ratio):
```
country                   0.0
location_name             0.0
latitude                  0.0
longitude                 0.0
timezone                  0.0
last_updated_epoch        0.0
last_updated              0.0
temperature_celsius       0.0
temperature_fahrenheit    0.0
condition_text            0.0
dtype: float64
```

## 2. Exploratory Data Analysis
- Global daily average temperature shows clear seasonality.
![global temp](eda_global_temp.png)

- Temperature vs humidity relationship (weak negative trend overall).
![temp vs humidity](eda_temp_vs_humidity.png)

## 3. Anomaly Detection
- Combined Z-score (>3σ) and IsolationForest (1% contamination) on per-city time series.
- Saved examples to `anomalies_temperature.csv` (if created).

## 4. Forecasting (Demo City: Abu Dhabi)
- **Models compared:** Naive (weekly), SARIMAX(1,1,1)(1,1,1,7), Quantile-GBM (P10/P50/P90).
- **Ensemble:** average of SARIMAX and P50.
  - Point forecasts: `forecast_next7_point.png`
  - Probabilistic fan: `forecast_next7_quantiles.png`
  - **Ensemble plot:** `forecast_next7_ensemble.png`

Backtest metrics:
```
{'city': 'Abu Dhabi', 'naive_rmse': 3.6704677267799726, 'sarimax_rmse': 2.453804224273599, 'q50_rmse': 3.6155836445040657, 'ensemble_rmse': 2.705638293650005, 'naive_mape': 7.18292200229427, 'sarimax_mape': 4.913296869692891, 'q50_mape': 6.947990728070833, 'ensemble_mape': 5.006486806898876}
```

## 5. Change-points, Heatwaves, Extreme Precip
- `change_points_recent.png` (if ruptures available)
- `heatwaves.csv` (≥P95 for ≥3 days)
- `extreme_precip.csv` (≥P95 daily)

## 6. Climate Analysis
- `climatology_country_monthly.csv`
- `climatology_continent_monthly.csv` (+ `climatology_continent_monthly.html`)

## 7. Environmental Impact (if AQ present)
- `aq_weather_correlations.csv` (+ `aq_vs_weather_top_scatter.png`)

## 8. Spatial Analysis & Geography
- `spatial_temp_map.html` (interactive city map)
- `city_temp_means.csv`
- `country_temp_rank.csv`

## 9. Feature Importance
- Model-based (GBR): `feature_importance_top20.png` / `.csv`
- Permutation: `feature_permutation_top20.png` / `.csv`

---

*Generated automatically on 2025-08-15 06:36 UTC*
