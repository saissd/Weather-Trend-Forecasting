#!/usr/bin/env python3
"""
Weather Trend Forecasting — Global Weather Repository (Advanced, Full)
Covers:
  • Advanced EDA + anomaly detection (Z-score + IsolationForest)
  • Forecasting with multiple models (Naive, SARIMAX, Quantile GBM)
  • Ensemble forecast (SARIMAX + P50)
  • Climate analysis (monthly climatology by country & continent)
  • Environmental impact (AQ correlations) if AQ columns exist
  • Feature importance (GBR + Permutation)
  • Spatial analysis (city map + country ranking)
  • Optional MLflow logging (+ system metrics when psutil is available)

Run:
  python run_analysis.py --data ./data/GlobalWeatherRepository.csv --out ./outputs --city "Abu Dhabi" --mlflow
"""

import argparse
from pathlib import Path
from datetime import datetime
import io, contextlib, unicodedata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
import statsmodels.api as sm

# ----- Optional extras (graceful if missing) -----
try:
    import ruptures as rpt
    HAS_RUPTURES = True
except Exception:
    HAS_RUPTURES = False

try:
    import mlflow
    import mlflow.sklearn
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False

# psutil guard for MLflow system metrics (safe if missing)
try:
    import psutil  # noqa: F401
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False

try:
    import plotly.express as px
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False

try:
    import country_converter as coco
    HAS_CC = True
except Exception:
    HAS_CC = False

try:
    from unidecode import unidecode
    HAS_UNIDECODE = True
except Exception:
    HAS_UNIDECODE = False


# ==================== Args ====================
def parse_args():
    p = argparse.ArgumentParser(description="Weather Trend Forecasting — Advanced")
    p.add_argument("--data", required=True, help="Path to GlobalWeatherRepository.csv")
    p.add_argument("--out", default="./outputs", help="Directory for artifacts")
    p.add_argument("--city", default=None, help="Optional: specific city for the demo forecast")
    p.add_argument("--mlflow", action="store_true", help="Enable MLflow logging to ./mlruns (if installed)")
    return p.parse_args()


# ==================== Helpers ====================
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    return df


def ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt_candidates = ["last_updated", "lastupdated", "time", "datetime"]
    dt_col = next((c for c in dt_candidates if c in df.columns), None)
    if dt_col is None:
        raise ValueError("No datetime column found. Expected one of: " + ", ".join(dt_candidates))
    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    if df[dt_col].isna().all():
        raise ValueError(f"Could not parse any datetimes from column '{dt_col}'.")
    return df.rename(columns={dt_col: "last_updated"})


def pick_temperature_column(df: pd.DataFrame) -> str:
    for c in ["temperature_celsius", "temp_c", "current_temp_c", "temperature", "temperature_c"]:
        if c in df.columns:
            return c
    raise ValueError("Temperature column not found (tried common variants).")


def weekly_naive_forecast(series: pd.Series, steps=7) -> pd.Series:
    if len(series) == 0:
        return pd.Series([], dtype=float)
    idx = pd.date_range(series.index.max() + pd.Timedelta(days=1), periods=steps, freq="D")
    if len(series) < 7:
        return pd.Series([float(series.iloc[-1])] * steps, index=idx, dtype=float)
    rep = int(np.ceil(steps / 7))
    vals = list(series.iloc[-7:].values) * rep
    return pd.Series(vals[:steps], index=idx, dtype=float)


def sarimax_forecast(train: pd.Series, steps=7, seasonal=7):
    model = sm.tsa.statespace.SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, seasonal),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    idx = pd.date_range(train.index.max() + pd.Timedelta(days=1), periods=steps, freq="D")
    pred = res.forecast(steps=steps)
    pred.index = idx
    return pred, res


def rmse(a, b) -> float:
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mape(a, b) -> float:
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    denom = np.maximum(1e-6, np.abs(a))
    return float(np.mean(np.abs((a - b) / denom)) * 100.0)


def build_ts(df_city: pd.DataFrame, temp_col: str) -> pd.Series:
    sub = df_city.sort_values("last_updated").copy()
    sub["date"] = pd.to_datetime(sub["last_updated"]).dt.floor("D")
    ts = sub.groupby("date")[temp_col].mean().asfreq("D")
    ts = ts.interpolate(limit_direction="both")
    return ts


def find_heatwaves(ts: pd.Series, q=0.95, min_len=3) -> pd.DataFrame:
    thr = float(ts.quantile(q))
    hot = (ts > thr).astype(int)
    groups = (hot == 0).cumsum()
    runs = hot.groupby(groups).cumsum()
    mask = runs >= min_len
    episodes = []
    if mask.any():
        block_id = (mask & hot.astype(bool)).groupby(groups).transform("max") > 0
        seg = ts[block_id]
        for g, chunk in seg.groupby(groups):
            if len(chunk) >= min_len:
                episodes.append({
                    "start": chunk.index.min().date(),
                    "end": chunk.index.max().date(),
                    "days": int(len(chunk)),
                    "max_temp_c": float(chunk.max()),
                    "mean_temp_c": float(chunk.mean()),
                    "threshold_c": thr,
                })
    return pd.DataFrame(episodes)


def extreme_precip(df_city: pd.DataFrame) -> pd.DataFrame:
    precip_col = None
    for c in ["precip_mm", "precipitation_mm", "precip_total_mm"]:
        if c in df_city.columns:
            precip_col = c
            break
    if precip_col is None:
        return pd.DataFrame()
    sub = df_city.copy()
    sub["date"] = pd.to_datetime(sub["last_updated"]).dt.floor("D")
    daily = sub.groupby("date")[precip_col].sum().rename("precip_mm")
    thr = float(daily.quantile(0.95))
    events = daily[daily >= thr].sort_index()
    out = events.reset_index().rename(columns={"date": "event_date"})
    out["threshold_mm"] = thr
    return out


def make_time_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.DataFrame({"date": dates})
    df["dayofyear"] = df["date"].dt.dayofyear
    df["dow"] = df["date"].dt.dayofweek
    df["sin_y"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["cos_y"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["sin_w"] = np.sin(2 * np.pi * df["dow"] / 7.0)
    df["cos_w"] = np.cos(2 * np.pi * df["dow"] / 7.0)
    return df


def build_lag_features(ts: pd.Series, max_lag=7) -> pd.DataFrame:
    df = ts.to_frame("y")
    for k in range(1, max_lag + 1):
        df[f"lag_{k}"] = df["y"].shift(k)
    feats = make_time_features(df.index)
    df = df.join(feats.set_index("date"))
    df = df.dropna()
    return df


def train_quantile_models(ts: pd.Series, max_lag=7, n_estimators=300, max_depth=3, random_state=42):
    df = build_lag_features(ts, max_lag=max_lag)
    X = df.drop(columns=["y"])
    y = df["y"]
    qs = [0.1, 0.5, 0.9]
    models = {}
    for q in qs:
        m = GradientBoostingRegressor(
            loss="quantile", alpha=q, n_estimators=n_estimators,
            max_depth=max_depth, random_state=random_state
        )
        m.fit(X, y)
        models[q] = m
    last_known = ts.iloc[-max_lag:].tolist()
    return models, last_known


def predict_quantiles(models, start_date: pd.Timestamp, horizon=7, last_known=None, max_lag=7):
    dates = pd.date_range(start_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    preds = {0.1: [], 0.5: [], 0.9: []}
    core_series = list(last_known[-max_lag:]) if last_known else []
    for d in dates:
        tf = make_time_features(pd.DatetimeIndex([d])).drop(columns=["date"], errors="ignore")
        row = {}
        for k in range(1, max_lag + 1):
            row[f"lag_{k}"] = core_series[-k] if len(core_series) >= k else np.nan
        row.update(tf.iloc[0].to_dict())
        X = pd.DataFrame([row]).ffill(axis=1)
        for q, m in models.items():
            preds[q].append(float(m.predict(X)[0]))
        core_series.append(preds[0.5][-1])
    out = pd.DataFrame({"date": dates, "p10": preds[0.1], "p50": preds[0.5], "p90": preds[0.9]})
    return out


# -------- Country normalization for continent mapping --------
NAME_FIXES_ORIG = {
    "Kyrghyzstan": "Kyrgyzstan",
    "Malásia": "Malaysia",
    "Komoren": "Comoros",
    "كولومبيا": "Colombia",
    "Estonie": "Estonia",
    "Гватемала": "Guatemala",
    "Inde": "India",
    "Letonia": "Latvia",
    "Польша": "Poland",
    "Polônia": "Poland",
    "Marrocos": "Morocco",
    "Турция": "Turkey",
    "Saudi Arabien": "Saudi Arabia",
    "Südkorea": "South Korea",
    "Bélgica": "Belgium",
    "Turkménistan": "Turkmenistan",
    "火鸡": "Turkey",
    "Jemen": "Yemen",
}
NAME_FIXES_ASCII = {
    "kyrghyzstan": "Kyrgyzstan",
    "malasia": "Malaysia",
    "komoren": "Comoros",
    "kolumbien": "Colombia",
    "estonie": "Estonia",
    "gvatemala": "Guatemala",
    "inde": "India",
    "letonia": "Latvia",
    "polsha": "Poland",
    "polonia": "Poland",
    "marrocos": "Morocco",
    "saudi arabien": "Saudi Arabia",
    "sudkorea": "South Korea",
    "belgica": "Belgium",
    "turkmenistan": "Turkmenistan",
    "jemen": "Yemen",
    "huo ji": "Turkey",
    "uae": "United Arab Emirates",
    "u.k.": "United Kingdom",
    "uk": "United Kingdom",
    "u.s.a": "United States",
    "usa": "United States",
    "us": "United States",
}
def _ascii_fold(s: str) -> str:
    if HAS_UNIDECODE:
        return unidecode(s)
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
def normalize_country_name(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return val
    s = str(val).strip()
    if not s:
        return s
    if s in NAME_FIXES_ORIG:
        return NAME_FIXES_ORIG[s]
    s_ascii = _ascii_fold(s)
    key = s_ascii.lower()
    if key in NAME_FIXES_ASCII:
        return NAME_FIXES_ASCII[key]
    s_ascii = s_ascii.replace("Republic of ", "").replace(" the ", " ").strip()
    return s_ascii.title()


# ==================== Main ====================
def main():
    args = parse_args()
    data_path = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) LOAD
    print(f"[1/8] Loading {data_path}")
    df = pd.read_csv(data_path, low_memory=False)
    orig_shape = df.shape
    df = standardize_columns(df)
    df = ensure_datetime(df)

    # 2) BASIC CLEANING
    print("[2/8] Cleaning…")
    subset = [c for c in ["country", "location_name", "last_updated"] if c in df.columns]
    if subset:
        df = df.drop_duplicates(subset=subset)
    after_dups = len(df)

    # coerce some numeric columns
    for c in ["pressure_mb", "uv", "feelslike_c", "feelslike_f", "gust_mph", "gust_kph", "wind_kph", "wind_mph", "humidity"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # missing overview
    missing_ratios = df.isna().mean().sort_values(ascending=False)

    # impute numeric with per-city median then global median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    city_keys = [c for c in ["country", "location_name"] if c in df.columns]
    for c in num_cols:
        med = df.groupby(city_keys)[c].transform("median") if city_keys else None
        if med is not None:
            df[c] = df[c].fillna(med)
        df[c] = df[c].fillna(df[c].median())

    # 3) EDA
    print("[3/8] EDA…]")
    temp_col = pick_temperature_column(df)
    precip_col = "precip_mm" if "precip_mm" in df.columns else None

    g = df.copy()
    g["date"] = pd.to_datetime(g["last_updated"]).dt.date
    global_daily = g.groupby("date")[temp_col].mean().reset_index()

    plt.figure()
    plt.plot(pd.to_datetime(global_daily["date"]), global_daily[temp_col])
    plt.title("Global Average Temperature (Daily)")
    plt.xlabel("Date"); plt.ylabel("Temp (°C)")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_global_temp.png"); plt.close()

    if precip_col:
        plt.figure()
        plt.hist(df[precip_col].dropna(), bins=40)
        plt.title("Precipitation (mm) Distribution")
        plt.xlabel("Precip (mm)"); plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(out_dir / "eda_precip_hist.png"); plt.close()

    if "humidity" in df.columns:
        plt.figure()
        plt.scatter(df["humidity"], df[temp_col], s=5, alpha=0.3)
        plt.title("Temperature vs Humidity")
        plt.xlabel("Humidity (%)"); plt.ylabel("Temp (°C)")
        plt.tight_layout()
        plt.savefig(out_dir / "eda_temp_vs_humidity.png"); plt.close()

    # 4) ANOMALY DETECTION
    print("[4/8] Anomaly detection…")

    def zscore_anomalies(s: pd.Series, thresh=3.0):
        z = (s - s.mean()) / (s.std(ddof=0) + 1e-9)
        return (np.abs(z) > thresh)

    counts = df.groupby("location_name").size().sort_values(ascending=False) if "location_name" in df.columns else pd.Series(dtype=int)
    cities = counts[counts >= 200].index[:50] if not counts.empty else []
    anom_rows = []
    if len(cities) > 0:
        iso = IsolationForest(n_estimators=150, contamination=0.01, random_state=42)
        for city_nm in cities:
            sub = df[df["location_name"] == city_nm].sort_values("last_updated")
            if len(sub) < 30:
                continue
            zmask = zscore_anomalies(sub[temp_col])
            feats = [temp_col] + [c for c in ["humidity", "wind_kph"] if c in sub.columns]
            X = sub[feats].fillna(sub[feats].median())
            y_iso = iso.fit_predict(X)  # -1 anomaly
            imask = pd.Series(y_iso == -1, index=sub.index)
            anymask = zmask | imask
            if anymask.any():
                keep_cols = ["country", "location_name", "last_updated", temp_col] + [c for c in ["humidity", "wind_kph"] if c in sub.columns]
                anom = sub.loc[anymask, [c for c in keep_cols if c in sub.columns]].copy()
                anom["zscore_flag"] = zmask.loc[anom.index].values
                anom["iforest_flag"] = imask.loc[anom.index].values
                anom_rows.append(anom)
    anom_df = pd.concat(anom_rows, ignore_index=True) if anom_rows else pd.DataFrame()
    if not anom_df.empty:
        anom_df.to_csv(out_dir / "anomalies_temperature.csv", index=False)

    # 5) FORECASTING (Multiple + Ensemble)
    print("[5/8] Forecasting…")
    if args.city:
        demo_city = args.city
        if "location_name" not in df.columns or (df["location_name"] == demo_city).sum() == 0:
            print(f"⚠️  Requested city '{demo_city}' not found. Falling back to city with most records.")
            demo_city = counts.index[0] if not counts.empty else None
    else:
        demo_city = counts.index[0] if not counts.empty else None

    metrics = {}
    change_points = []
    hw_df = pd.DataFrame()
    xp_df = pd.DataFrame()

    if demo_city:
        df_city = df[df["location_name"] == demo_city].copy()
        ts = build_ts(df_city, temp_col)

        # --- Backtest with 3 models + Ensemble ---
        test_horizon, test_points = 7, min(30, max(7, len(ts)//4))
        pred_naive_all, pred_sar_all, pred_q50_all, pred_ens_all, true_all = [], [], [], [], []

        for i in range(0, test_points, test_horizon):
            k = test_points - i
            train_slice = ts[:-k] if k > 0 else ts.copy()
            true_slice  = ts[-k:][:test_horizon]
            if len(train_slice) < 16 or len(true_slice) == 0:
                continue

            naive_pred = weekly_naive_forecast(train_slice, steps=len(true_slice))
            sar_pred, _ = sarimax_forecast(train_slice, steps=len(true_slice), seasonal=7)

            q_models, last_known_bt = train_quantile_models(train_slice, max_lag=7)
            qdf_bt = predict_quantiles(q_models, train_slice.index.max(), horizon=len(true_slice),
                                       last_known=last_known_bt, max_lag=7)
            q50_pred = qdf_bt["p50"].values

            ens_pred = 0.5 * sar_pred.values + 0.5 * q50_pred

            pred_naive_all += list(naive_pred.values)
            pred_sar_all   += list(sar_pred.values)
            pred_q50_all   += list(q50_pred)
            pred_ens_all   += list(ens_pred)
            true_all       += list(true_slice.values)

        if len(true_all) >= 7:
            metrics.update({
                "city": demo_city,
                "naive_rmse": rmse(true_all, pred_naive_all),
                "sarimax_rmse": rmse(true_all, pred_sar_all),
                "q50_rmse": rmse(true_all, pred_q50_all),
                "ensemble_rmse": rmse(true_all, pred_ens_all),
                "naive_mape": mape(true_all, pred_naive_all),
                "sarimax_mape": mape(true_all, pred_sar_all),
                "q50_mape": mape(true_all, pred_q50_all),
                "ensemble_mape": mape(true_all, pred_ens_all),
            })

        # Final next 7: Naive + SARIMAX + Quantile + Ensemble
        if len(ts) >= 7:
            naive_next = weekly_naive_forecast(ts, steps=7)
            sar_next, _ = sarimax_forecast(ts, steps=7, seasonal=7)
            future_dates = pd.date_range(ts.index.max() + pd.Timedelta(days=1), periods=7, freq="D")

            plt.figure()
            window = min(60, len(ts))
            plt.plot(ts.index[-window:], ts.values[-window:])
            plt.title(f"{demo_city}: Last {window} Days Temperature (°C)")
            plt.xlabel("Date"); plt.ylabel("Temp (°C)")
            plt.tight_layout()
            plt.savefig(out_dir / "demo_city_last60.png"); plt.close()

            plt.figure()
            back = min(30, len(ts))
            plt.plot(ts.index[-back:], ts.values[-back:], label="Actual")
            plt.plot(future_dates, naive_next.values, label="Naive")
            plt.plot(future_dates, sar_next.values, label="SARIMAX")
            plt.title(f"{demo_city}: 7-Day Forecast (°C) — Point Forecasts")
            plt.xlabel("Date"); plt.ylabel("Temp (°C)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / "forecast_next7_point.png"); plt.close()

            models, last_known = train_quantile_models(ts, max_lag=7)
            qdf = predict_quantiles(models, ts.index.max(), horizon=7, last_known=last_known, max_lag=7)
            qdf.to_csv(out_dir / "forecast_next7_quantiles.csv", index=False)

            plt.figure()
            plt.plot(qdf["date"], qdf["p50"], label="Median (P50)")
            plt.fill_between(qdf["date"], qdf["p10"], qdf["p90"], alpha=0.2, label="80% band (P10–P90)")
            plt.title(f"{demo_city}: 7-Day Probabilistic Forecast (°C)")
            plt.xlabel("Date"); plt.ylabel("Temp (°C)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / "forecast_next7_quantiles.png"); plt.close()

            # Ensemble of SARIMAX & P50
            ens_next = 0.5 * sar_next.values + 0.5 * qdf["p50"].values
            plt.figure()
            plt.plot(future_dates, qdf["p50"].values, label="P50 (GBM)")
            plt.plot(future_dates, sar_next.values, label="SARIMAX")
            plt.plot(future_dates, ens_next, label="Ensemble", linewidth=3)
            plt.title(f"{demo_city}: 7-Day Forecast — Ensemble")
            plt.xlabel("Date"); plt.ylabel("Temp (°C)")
            plt.legend(); plt.tight_layout()
            plt.savefig(out_dir / "forecast_next7_ensemble.png"); plt.close()

        # Change-point detection
        if HAS_RUPTURES and len(ts) > 30:
            algo = rpt.Pelt(model="rbf").fit(ts.values)
            idx = algo.predict(pen=5)
            change_points = [ts.index[i-1] for i in idx[:-1]]
            plt.figure()
            back = min(120, len(ts))
            plt.plot(ts.index[-back:], ts.values[-back:])
            for cp in change_points:
                if cp >= ts.index[-back]:
                    plt.axvline(cp, color="red", alpha=0.4, linestyle="--")
            plt.title(f"{demo_city}: Recent Change-points")
            plt.xlabel("Date"); plt.ylabel("Temp (°C)")
            plt.tight_layout()
            plt.savefig(out_dir / "change_points_recent.png"); plt.close()

        # Heatwaves & extreme precipitation
        hw_df = find_heatwaves(ts, q=0.95, min_len=3)
        if not hw_df.empty:
            hw_df.to_csv(out_dir / "heatwaves.csv", index=False)
        xp_df = extreme_precip(df_city)
        if not xp_df.empty:
            xp_df.to_csv(out_dir / "extreme_precip.csv", index=False)

    # 6) FEATURE IMPORTANCE
    print("[6/8] Feature importance…")
    df_num = df.dropna(subset=[temp_col]).copy()
    target = df_num[temp_col]
    feat_df = df_num.select_dtypes(include=[np.number]).drop(columns=[temp_col], errors="ignore").copy()

    if len(feat_df) > 15000:
        idx = np.random.RandomState(42).choice(len(feat_df), size=15000, replace=False)
        X = feat_df.iloc[idx]; y = target.iloc[idx]
    else:
        X = feat_df; y = target

    if X.shape[1] >= 1 and len(X) >= 100:
        gbr = GradientBoostingRegressor(random_state=42)
        gbr.fit(X, y)
        importances = pd.Series(gbr.feature_importances_, index=X.columns).sort_values(ascending=False)[:20]
        imp_df = importances.reset_index()
        imp_df.columns = ["feature", "importance"]
        imp_df.to_csv(out_dir / "feature_importance_top20.csv", index=False)

        plt.figure()
        plt.barh(importances.index[::-1], importances.values[::-1])
        plt.title("Top 20 Feature Importances (GBR)")
        plt.xlabel("Importance"); plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(out_dir / "feature_importance_top20.png"); plt.close()

        # Permutation importance (model-agnostic)
        pi = permutation_importance(gbr, X, y, n_repeats=10, random_state=42)
        pi_series = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)[:20]
        pi_df = pi_series.reset_index(); pi_df.columns = ["feature", "perm_importance"]
        pi_df.to_csv(out_dir / "feature_permutation_top20.csv", index=False)

        plt.figure()
        plt.barh(pi_series.index[::-1], pi_series.values[::-1])
        plt.title("Top 20 Feature Importances (Permutation)")
        plt.xlabel("Importance"); plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(out_dir / "feature_permutation_top20.png"); plt.close()

    # ---- Climate analysis: monthly climatology by country & continent ----
    df["year"] = pd.to_datetime(df["last_updated"]).dt.year
    df["month"] = pd.to_datetime(df["last_updated"]).dt.month

    clim_country = (
        df.groupby(["country", "month"])[temp_col]
        .mean().reset_index().rename(columns={temp_col: "temp_mean"})
    )
    clim_country.to_csv(out_dir / "climatology_country_monthly.csv", index=False)

    if HAS_CC and "country" in df.columns:
        # Clean messy names first
        df["country_clean"] = df["country"].apply(normalize_country_name)

        # Convert to continent while silencing coco's prints
        cc = coco.CountryConverter()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            df["continent"] = cc.convert(
                names=df["country_clean"],
                to="continent",
                not_found=None,
            )

        # Optional second pass on any remaining NaNs using ascii-lowered keys
        still_na = df["continent"].isna()
        if still_na.any():
            retry_vals = df.loc[still_na, "country_clean"].apply(lambda x: _ascii_fold(str(x)).lower())
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                df.loc[still_na, "continent"] = cc.convert(
                    names=retry_vals, to="continent", not_found=None,
                )

        if df["continent"].notna().any():
            clim_cont = (
                df.dropna(subset=["continent"])
                  .groupby(["continent", "month"])[temp_col]
                  .mean().reset_index().rename(columns={temp_col: "temp_mean"})
            )
            clim_cont.to_csv(out_dir / "climatology_continent_monthly.csv", index=False)
            if HAS_PLOTLY and len(clim_cont) > 0:
                try:
                    fig = px.line(
                        clim_cont, x="month", y="temp_mean", color="continent",
                        markers=True, title="Monthly Climatology by Continent"
                    )
                    fig.write_html(str(out_dir / "climatology_continent_monthly.html"))
                    try:
                        fig.write_image(str(out_dir / "climatology_continent_monthly.png"))
                    except Exception:
                        pass
                except Exception:
                    pass
        else:
            print("Continent mapping: no matches after normalization (skipping plots).")
    else:
        print("Continent mapping skipped (install country_converter).")

    # ---- Environmental impact: AQ vs weather correlations (if columns exist) ----
    aq_cols = [c for c in ["pm2_5", "pm10", "no2", "o3", "so2", "co", "aqi", "air_quality_index"] if c in df.columns]
    wx_cols = [c for c in ["humidity", "wind_kph", "wind_mph", "pressure_mb", "uv", temp_col, "precip_mm"] if c in df.columns]
    if aq_cols and wx_cols:
        corr_rows = []
        for aq in aq_cols:
            for wx in wx_cols:
                s = df[[aq, wx]].dropna()
                if len(s) >= 100:
                    r = float(s[aq].corr(s[wx]))
                    corr_rows.append({"aq_metric": aq, "weather_var": wx, "pearson_r": r, "n": len(s)})
        aq_corr = pd.DataFrame(corr_rows).sort_values("pearson_r", key=lambda x: x.abs(), ascending=False)
        if not aq_corr.empty:
            aq_corr.to_csv(out_dir / "aq_weather_correlations.csv", index=False)
            top = aq_corr.iloc[0]
            s = df[[top["aq_metric"], top["weather_var"]]].dropna()
            plt.figure()
            plt.scatter(s[top["aq_metric"]], s[top["weather_var"]], s=8, alpha=0.25)
            plt.title(f"Air Quality vs Weather: {top['aq_metric']} vs {top['weather_var']} (r={top['pearson_r']:.2f})")
            plt.xlabel(top["aq_metric"]); plt.ylabel(top["weather_var"])
            plt.tight_layout()
            plt.savefig(out_dir / "aq_vs_weather_top_scatter.png"); plt.close()

    # ---- Spatial analysis: maps & geographic rankings ----
    lat_col = next((c for c in ["lat", "latitude"] if c in df.columns), None)
    lon_col = next((c for c in ["lon", "longitude", "lng"] if c in df.columns), None)

    if lat_col and lon_col and "location_name" in df.columns:
        city_agg = (
            df.groupby(["location_name", "country"])[[temp_col, lat_col, lon_col]]
            .mean().reset_index().rename(columns={temp_col: "temp_mean"})
        )
        city_agg.to_csv(out_dir / "city_temp_means.csv", index=False)

        if HAS_PLOTLY:
            try:
                fig = px.scatter_geo(
                    city_agg,
                    lat=lat_col, lon=lon_col,
                    hover_name="location_name",
                    color="temp_mean",
                    color_continuous_scale="Turbo",
                    title="City Mean Temperature (°C)",
                )
                fig.write_html(str(out_dir / "spatial_temp_map.html"))
            except Exception:
                pass

    country_rank = df.groupby("country")[temp_col].mean().sort_values(ascending=False).reset_index()
    country_rank.columns = ["country", "temp_mean"]
    country_rank.to_csv(out_dir / "country_temp_rank.csv", index=False)

    # 7) REPORT
    print("[7/8] Writing report…")
    mission = (
        "**PM Accelerator mission:** Break down financial barriers and achieve educational fairness. "
        "Empower professionals to launch 1,000+ AI products and become the next generation of AI product leaders."
    )

    def as_block(obj):
        try:
            return "```\n" + str(obj) + "\n```"
        except Exception:
            return ""

    md = f"""
# Weather Trend Forecasting — Global Weather Repository (Advanced)

**Author:** Sai Deshith  
**Data:** Kaggle Global Weather Repository  
**Time span:** {df['last_updated'].min().date()} → {df['last_updated'].max().date()}  
**Cities:** {df['location_name'].nunique() if 'location_name' in df.columns else '—'} across {df['country'].nunique() if 'country' in df.columns else '—'} countries

---

{mission}

---

## 1. Data Cleaning
- Original shape: {orig_shape}
- After removing duplicate (country, city, timestamp) rows: {after_dups} rows
- Numeric missing values imputed with per-city median then global median.
- Parsed `last_updated` as datetime; created daily aggregates for EDA/modeling.

Top missing columns (ratio):
{as_block(missing_ratios.head(10))}

## 2. Exploratory Data Analysis
- Global daily average temperature shows clear seasonality.
![global temp](eda_global_temp.png)

- Temperature vs humidity relationship (weak negative trend overall).
![temp vs humidity](eda_temp_vs_humidity.png)

## 3. Anomaly Detection
- Combined Z-score (>3σ) and IsolationForest (1% contamination) on per-city time series.
- Saved examples to `anomalies_temperature.csv` (if created).

## 4. Forecasting (Demo City: {demo_city if demo_city else '—'})
- **Models compared:** Naive (weekly), SARIMAX(1,1,1)(1,1,1,7), Quantile-GBM (P10/P50/P90).
- **Ensemble:** average of SARIMAX and P50.
  - Point forecasts: `forecast_next7_point.png`
  - Probabilistic fan: `forecast_next7_quantiles.png`
  - **Ensemble plot:** `forecast_next7_ensemble.png`

Backtest metrics:
{as_block(metrics) if metrics else "— (insufficient backtest window)"}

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

*Generated automatically on {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}*
"""
    (out_dir / "REPORT.md").write_text(md, encoding="utf-8")

    # 8) MLOps logging (optional)
    if args.mlflow and HAS_MLFLOW:
        mlflow.set_tracking_uri("file:./mlruns")

        # Enable system metrics only if psutil is present
        if HAS_PSUTIL:
            try:
                mlflow.enable_system_metrics_logging()
            except Exception:
                pass

        with mlflow.start_run(
            run_name=f"weather-forecast-{args.city or (demo_city or 'global')}",
            log_system_metrics=HAS_PSUTIL
        ):
            mlflow.log_param("city", args.city or (demo_city if demo_city else 'N/A'))
            mlflow.log_param("quantile_model", "GBR quantile (p10/p50/p90)")
            if metrics:
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(k, v)
            # Log artifacts if present
            for fn in [
                "REPORT.md", "eda_global_temp.png", "eda_temp_vs_humidity.png",
                "eda_precip_hist.png", "demo_city_last60.png", "forecast_next7_point.png",
                "forecast_next7_quantiles.png", "forecast_next7_quantiles.csv",
                "forecast_next7_ensemble.png", "change_points_recent.png", "heatwaves.csv",
                "extreme_precip.csv", "feature_importance_top20.png", "feature_importance_top20.csv",
                "feature_permutation_top20.png", "feature_permutation_top20.csv",
                "climatology_country_monthly.csv", "climatology_continent_monthly.csv",
                "climatology_continent_monthly.html", "aq_weather_correlations.csv",
                "aq_vs_weather_top_scatter.png", "spatial_temp_map.html",
                "city_temp_means.csv", "country_temp_rank.csv",
            ]:
                p = out_dir / fn
                if p.exists():
                    mlflow.log_artifact(str(p))
        print("[8/8] MLflow run logged at ./mlruns")
    else:
        print("[8/8] Done! (MLflow disabled)")


if __name__ == "__main__":
    main()
