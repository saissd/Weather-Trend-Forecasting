# Streamlit Insights Dashboard — Global Weather Repository (Advanced)
# Run: streamlit run streamlit_insights.py

import io
import contextlib
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Optional libs (graceful fallbacks)
try:
    import ruptures as rpt
    HAS_RUPTURES = True
except Exception:
    HAS_RUPTURES = False

try:
    import statsmodels.api as sm
    HAS_SM = True
except Exception:
    HAS_SM = False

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
    import mlflow
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False

from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.inspection import permutation_importance


# -------------------- Page --------------------
st.set_page_config(page_title="Weather Insights — Sai Deshith", page_icon="🌤️", layout="wide")
st.title("🌤️ Weather Insights — Global Weather Repository")

# Persist loader state
if "loaded" not in st.session_state:
    st.session_state.loaded = False
if "csv_path" not in st.session_state:
    st.session_state.csv_path = "./data/sample.csv"
if "_use_upload" not in st.session_state:
    st.session_state._use_upload = False


# -------------------- Helpers --------------------
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and normalize separators to underscores."""
    df = df.copy()
    df.columns = (
        df.columns
          .str.strip()
          .str.lower()
          .str.replace(r"[ \-\.\/]+", "_", regex=True)
          .str.replace(r"__+", "_", regex=True)
    )
    return df

def ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["last_updated", "lastupdated", "time", "datetime"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
            df = df.rename(columns={c: "last_updated"})
            return df
    st.error("No datetime-like column found (expected one of last_updated/lastupdated/time/datetime).")
    st.stop()

def pick_temperature_column(df: pd.DataFrame) -> str:
    for c in ["temperature_celsius", "temp_c", "current_temp_c", "temperature", "temperature_c"]:
        if c in df.columns:
            return c
    st.error("Temperature column not found (tried common variants)."); st.stop()

def build_ts(df_city: pd.DataFrame, temp_col: str) -> pd.Series:
    sub = df_city.sort_values("last_updated").copy()
    sub["date"] = pd.to_datetime(sub["last_updated"]).dt.floor("D")
    ts = sub.groupby("date")[temp_col].mean().asfreq("D")
    ts = ts.interpolate(limit_direction="both")
    return ts

def weekly_naive_forecast(series: pd.Series, steps: int = 7) -> pd.Series:
    if len(series) < 7:
        idx = pd.date_range(series.index.max() + pd.Timedelta(days=1), periods=steps, freq="D")
        return pd.Series([float(series.iloc[-1])] * steps, index=idx)
    rep = int(np.ceil(steps/7))
    vals = list(series.iloc[-7:].values) * rep
    idx = pd.date_range(series.index.max() + pd.Timedelta(days=1), periods=steps, freq="D")
    return pd.Series(vals[:steps], index=idx)

def sarimax_forecast(train: pd.Series, steps=7, seasonal=7) -> Tuple[pd.Series, Optional[object]]:
    if not HAS_SM:
        idx = pd.date_range(train.index.max()+pd.Timedelta(days=1), periods=steps, freq="D")
        return pd.Series([np.nan]*steps, index=idx), None
    model = sm.tsa.statespace.SARIMAX(
        train, order=(1,1,1), seasonal_order=(1,1,1,seasonal),
        enforce_stationarity=False, enforce_invertibility=False
    )
    res = model.fit(disp=False)
    pred = res.forecast(steps=steps)
    pred.index = pd.date_range(train.index.max()+pd.Timedelta(days=1), periods=steps, freq="D")
    return pred, res

def make_time_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.DataFrame({"date": dates})
    df["dayofyear"] = df["date"].dt.dayofyear
    df["dow"] = df["date"].dt.dayofweek
    df["sin_y"] = np.sin(2*np.pi*df["dayofyear"]/365.25)
    df["cos_y"] = np.cos(2*np.pi*df["dayofyear"]/365.25)
    df["sin_w"] = np.sin(2*np.pi*df["dow"]/7.0)
    df["cos_w"] = np.cos(2*np.pi*df["dow"]/7.0)
    return df

def build_lag_features(ts: pd.Series, max_lag=7) -> pd.DataFrame:
    df = ts.to_frame("y")
    for k in range(1, max_lag+1):
        df[f"lag_{k}"] = df["y"].shift(k)
    feats = make_time_features(df.index)
    df = df.join(feats.set_index("date")).dropna()
    return df

def train_quantile_models(ts: pd.Series, max_lag=7, n_estimators=300, max_depth=3, random_state=42):
    df = build_lag_features(ts, max_lag=max_lag)
    X, y = df.drop(columns=["y"]), df["y"]
    models = {}
    for q in [0.1, 0.5, 0.9]:
        m = GradientBoostingRegressor(loss="quantile", alpha=q,
                                      n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
        m.fit(X, y); models[q] = m
    last_known = ts.iloc[-max_lag:].tolist()
    return models, last_known

def predict_quantiles(models, start_date: pd.Timestamp, horizon=7, last_known=None, max_lag=7) -> pd.DataFrame:
    dates = pd.date_range(start_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    preds = {0.1: [], 0.5: [], 0.9: []}
    core = list(last_known[-max_lag:]) if last_known else []
    for d in dates:
        tf = make_time_features(pd.DatetimeIndex([d])).drop(columns=["date"], errors="ignore")
        row = {f"lag_{k}": (core[-k] if len(core) >= k else np.nan) for k in range(1, max_lag+1)}
        row.update(tf.iloc[0].to_dict())
        X = pd.DataFrame([row]).ffill(axis=1)
        for q, m in models.items():
            preds[q].append(float(m.predict(X)[0]))
        core.append(preds[0.5][-1])
    return pd.DataFrame({"date": dates, "p10": preds[0.1], "p50": preds[0.5], "p90": preds[0.9]})

# ---- AQ alias helpers ----
AQ_ALIASES = {
    "pm2_5": ["pm2_5", "pm2.5", "pm25", "pm_2_5"],
    "pm10":  ["pm10", "pm_10"],
    "no2":   ["no2", "nitrogen_dioxide"],
    "o3":    ["o3", "ozone"],
    "so2":   ["so2", "sulfur_dioxide", "sulphur_dioxide"],
    "co":    ["co", "carbon_monoxide"],
    "aqi":   ["aqi", "air_quality_index", "air_quality", "airqualityindex"],
}
def find_alias_columns(df: pd.DataFrame, aliases: dict) -> dict:
    found = {}
    for canon, opts in aliases.items():
        for name in opts:
            if name in df.columns:
                found[canon] = name
                break
    return found

def to_continent_safe(series: pd.Series) -> pd.Series:
    """Map country -> continent, silencing coco's verbose output."""
    if not HAS_CC:
        return pd.Series([None]*len(series), index=series.index)
    cc = coco.CountryConverter()
    with contextlib.redirect_stdout(io.StringIO()):
        vals = cc.convert(names=series, to="continent", not_found=None)
    return pd.Series(vals, index=series.index)


# -------------------- Data loader (cached for path loads) --------------------
@st.cache_data(show_spinner=False)
def load_data(path: str):
    df = pd.read_csv(path, low_memory=False)
    return ensure_datetime(standardize_columns(df))


# -------------------- Sidebar: load + options --------------------
with st.sidebar:
    st.markdown("### Load dataset")
    uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"], key="csv_upl")
    st.session_state.csv_path = st.text_input("Or CSV path", st.session_state.csv_path)
    if st.button("Load", use_container_width=True):
        st.session_state._use_upload = uploaded is not None
        st.session_state.loaded = True
        st.success("Dataset loaded. You can switch tabs & cities freely.")

    st.markdown("---")
    log_to_mlflow = st.checkbox("Log forecast to MLflow", value=False)
    st.caption("Tip: keep full CSV outside the repo or git-ignore it; ship a small sample for quick demos.")

if not st.session_state.loaded:
    st.info("Upload a CSV or enter a path, then click **Load**.")
    st.stop()

# Load DF (uploaded or path)
if st.session_state._use_upload and uploaded is not None:
    df = pd.read_csv(io.BytesIO(uploaded.getvalue()), low_memory=False)
    df = ensure_datetime(standardize_columns(df))
else:
    df = load_data(st.session_state.csv_path)

# Status & quick meta
st.markdown(
    f"<div style='opacity:.7;margin-top:-8px'>Status: <b>READY</b> — "
    f"{len(df):,} rows, {df.shape[1]} cols, "
    f"{df['last_updated'].min().date()} → {df['last_updated'].max().date()}</div>",
    unsafe_allow_html=True,
)

# Ensure columns
temp_col = pick_temperature_column(df)
if "location_name" not in df.columns:
    st.error("`location_name` column not found — cannot list cities."); st.stop()

# City selection
cities = sorted(df["location_name"].dropna().unique().tolist())
city = st.selectbox("City", cities, index=0 if cities else None, key="city_select")
if not city:
    st.warning("Select a city to continue."); st.stop()

df_city = df[df["location_name"] == city]
ts = build_ts(df_city, temp_col)

# Determine AQ availability up front (used to show/hide the tab)
aq_map_global = find_alias_columns(df, AQ_ALIASES)
HAS_AQ = len(aq_map_global) > 0

# -------------------- Tabs (AQ tab is conditional) --------------------
tab_names = [
    "EDA",
    "Anomalies & Regimes",
    "Forecast (Probabilistic + Ensemble)",
    "Feature Importance",
    "Climate",
]
if HAS_AQ:
    tab_names.append("AQ Impact")  # only if present
tab_names.append("Spatial")

tabs = st.tabs(tab_names)
ti = 0
tab_eda = tabs[ti]; ti += 1
tab_anom = tabs[ti]; ti += 1
tab_fc = tabs[ti]; ti += 1
tab_fi = tabs[ti]; ti += 1
tab_clim = tabs[ti]; ti += 1
tab_aq = tabs[ti]; ti += 1 if HAS_AQ else 0
tab_spatial = tabs[ti]

# ----- EDA -----
with tab_eda:
    st.subheader("Global EDA")
    g = df.copy(); g["date"] = pd.to_datetime(g["last_updated"]).dt.date
    global_daily = g.groupby("date")[temp_col].mean().reset_index()
    st.line_chart(pd.DataFrame({"date": pd.to_datetime(global_daily["date"]), "temp": global_daily[temp_col]}).set_index("date"))
    colA, colB = st.columns(2)
    with colA:
        if "humidity" in df.columns:
            st.write("Temperature vs Humidity")
            st.scatter_chart(df[["humidity", temp_col]].dropna().rename(columns={temp_col: "temp"}))
        else:
            st.info("Column `humidity` not present.")
    with colB:
        precip_col = next((c for c in ["precip_mm", "total_precip_mm", "precipitation_mm", "precipitation"] if c in df.columns), None)
        if precip_col:
            st.write("Precipitation distribution")
            fig, ax = plt.subplots()
            ax.hist(df[precip_col].dropna(), bins=40)
            ax.set_xlabel(precip_col); ax.set_ylabel("Count")
            st.pyplot(fig, clear_figure=True)
        else:
            st.info("No precipitation column found.")

# ----- Anomalies & Regimes -----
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

with tab_anom:
    st.subheader(f"{city}: Change-points & Heatwaves")
    c1, c2 = st.columns(2)
    with c1:
        st.write("Recent change-points (requires `ruptures`).")
        if HAS_RUPTURES and len(ts) > 30:
            algo = rpt.Pelt(model="rbf").fit(ts.values)
            idx = algo.predict(pen=5)
            cps = [ts.index[i-1] for i in idx[:-1]]
            back = min(120, len(ts))
            fig, ax = plt.subplots()
            ax.plot(ts.index[-back:], ts.values[-back:])
            for cp in cps:
                if cp >= ts.index[-back]:
                    ax.axvline(cp, color="red", alpha=0.4, linestyle="--")
            ax.set_xlabel("Date"); ax.set_ylabel("Temp (°C)")
            st.pyplot(fig, clear_figure=True)
        else:
            st.info("Install `ruptures` to enable change-point detection.")
    with c2:
        hw = find_heatwaves(ts, q=0.95, min_len=3)
        st.write("Heatwaves (≥95th percentile for ≥3 consecutive days)")
        st.dataframe(hw if not hw.empty else pd.DataFrame({"info":["No heatwave episodes detected."]}),
                     use_container_width=True)

    st.markdown("---")
    st.subheader("Outliers (Z-score + IsolationForest)")
    if len(df_city) >= 50:
        iso = IsolationForest(n_estimators=150, contamination=0.01, random_state=42)
        feats = [temp_col] + [c for c in ["humidity", "wind_kph"] if c in df_city.columns]
        X = df_city[feats].fillna(df_city[feats].median())
        z = (df_city[temp_col] - df_city[temp_col].mean())/(df_city[temp_col].std(ddof=0)+1e-9)
        imask = iso.fit_predict(X) == -1
        out_df = df_city.loc[(np.abs(z) > 3) | imask, ["last_updated", "country", "location_name", temp_col] + feats[1:]]
        st.dataframe(out_df.sort_values("last_updated").tail(200), use_container_width=True, height=240)
    else:
        st.info("Not enough rows in this city to run outlier detection.")

# ----- Forecast (Prob + Ensemble) -----
with tab_fc:
    st.subheader(f"{city}: 7-day Probabilistic Forecast (P10 / P50 / P90) + Ensemble")
    df_lag = build_lag_features(ts, max_lag=7)
    if df_lag.empty:
        st.warning("Insufficient data to build lag features."); st.stop()
    X, y = df_lag.drop(columns=["y"]), df_lag["y"]
    models = {q: GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=300, max_depth=3, random_state=42).fit(X,y)
              for q in [0.1, 0.5, 0.9]}
    last_known = ts.iloc[-7:].tolist()
    qdf = predict_quantiles(models, ts.index.max(), horizon=7, last_known=last_known, max_lag=7)
    st.line_chart(qdf.set_index("date")[["p50"]], height=260)
    st.area_chart(qdf.set_index("date")[["p10","p90"]], height=160)

    sar, _ = sarimax_forecast(ts, steps=7, seasonal=7)
    ens = 0.5 * sar.values + 0.5 * qdf["p50"].values
    fig, ax = plt.subplots()
    ax.plot(qdf["date"], qdf["p50"], label="P50 (GBM)")
    ax.plot(qdf["date"], sar.values, label="SARIMAX")
    ax.plot(qdf["date"], ens, label="Ensemble", linewidth=3)
    ax.set_title("7-Day Forecast — Ensemble"); ax.set_xlabel("Date"); ax.set_ylabel("Temp (°C)"); ax.legend()
    st.pyplot(fig, clear_figure=True)

    def rmse(a,b): a,b=np.array(a),np.array(b); return float(np.sqrt(np.mean((a-b)**2)))
    horizon, points = 7, min(28, max(7, len(ts)//4))
    pred_naive, pred_sar, pred_q50, pred_ens, truth = [], [], [], [], []
    for i in range(0, points, horizon):
        k = points - i
        train = ts[:-k] if k > 0 else ts.copy()
        true = ts[-k:][:horizon]
        if len(train) < 16 or len(true)==0: continue
        naive = weekly_naive_forecast(train, steps=len(true))
        s,_ = sarimax_forecast(train, steps=len(true), seasonal=7)
        qm, lk = train_quantile_models(train)
        qbt = predict_quantiles(qm, train.index.max(), horizon=len(true), last_known=lk)
        e = 0.5*s.values + 0.5*qbt["p50"].values
        pred_naive += list(naive.values); pred_sar += list(s.values)
        pred_q50 += list(qbt["p50"].values); pred_ens += list(e); truth += list(true.values)
    if len(truth) >= 7:
        st.write(f"**Backtest:** Ensemble RMSE={rmse(truth, pred_ens):.2f}")

    st.download_button("Download forecast CSV", qdf.to_csv(index=False).encode("utf-8"),
                       file_name=f"{city}_forecast_quantiles.csv", mime="text/csv")

    if log_to_mlflow and HAS_MLFLOW:
        mlflow.set_tracking_uri("file:./mlruns")
        try:
            import psutil  # noqa
            log_sys = True
        except Exception:
            log_sys = False
        with mlflow.start_run(run_name=f"dashboard-{city}", log_system_metrics=log_sys):
            mlflow.log_param("city", city)
            mlflow.log_param("quantile_model", "GBR p10/p50/p90")
            if len(truth) >= 7:
                mlflow.log_metric("bt_rmse_ensemble", rmse(truth, pred_ens))
            mlflow.log_text(qdf.to_csv(index=False), artifact_file=f"{city}_forecast_quantiles.csv")
            fig2, ax2 = plt.subplots()
            ax2.plot(qdf["date"], qdf["p50"], label="P50"); ax2.plot(qdf["date"], sar.values, label="SARIMAX")
            ax2.fill_between(qdf["date"], qdf["p10"], qdf["p90"], alpha=0.2, label="P10–P90"); ax2.legend()
            ax2.set_title(f"{city} — 7-day Probabilistic Forecast"); fig2.tight_layout()
            Path("./outputs").mkdir(exist_ok=True)
            img_path = f"./outputs/{city}_forecast.png"; fig2.savefig(img_path); plt.close(fig2)
            mlflow.log_artifact(img_path)
        st.success("Logged to MLflow (./mlruns).")

# ----- Feature Importance -----
with tab_fi:
    st.subheader("Feature Importance (GBR + Permutation)")
    df_num = df.dropna(subset=[temp_col]).copy()
    y = df_num[temp_col]
    X = df_num.select_dtypes(include=[np.number]).drop(columns=[temp_col], errors="ignore").copy()
    if len(X) > 15000:
        idx = np.random.RandomState(42).choice(len(X), size=15000, replace=False)
        X = X.iloc[idx]; y = y.iloc[idx]
    if X.shape[1] < 1 or len(X) < 100:
        st.info("Not enough numerical features/rows to compute importance.")
    else:
        gbr = GradientBoostingRegressor(random_state=42).fit(X, y)
        imp = pd.Series(gbr.feature_importances_, index=X.columns).sort_values(ascending=False)[:20]
        fig, ax = plt.subplots(); ax.barh(imp.index[::-1], imp.values[::-1]); ax.set_title("Top 20 (GBR)")
        st.pyplot(fig, clear_figure=True)
        pi = permutation_importance(gbr, X, y, n_repeats=10, random_state=42)
        pis = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)[:20]
        fig2, ax2 = plt.subplots(); ax2.barh(pis.index[::-1], pis.values[::-1]); ax2.set_title("Top 20 (Permutation)")
        st.pyplot(fig2, clear_figure=True)

# ----- Climate -----
with tab_clim:
    st.subheader("Climate: Monthly Climatology")
    df["month"] = pd.to_datetime(df["last_updated"]).dt.month
    cty = (df.groupby(["country", "month"])[temp_col].mean()
             .reset_index().rename(columns={temp_col: "temp_mean"}))
    st.dataframe(cty.head(20), use_container_width=True)
    if HAS_CC:
        cont = to_continent_safe(df["country"])
        dfc = df.copy(); dfc["continent"] = cont
        clim_cont = (dfc.dropna(subset=["continent"])
                       .groupby(["continent", "month"])[temp_col]
                       .mean().reset_index().rename(columns={temp_col: "temp_mean"}))
        if HAS_PLOTLY and not clim_cont.empty:
            st.plotly_chart(px.line(clim_cont, x="month", y="temp_mean", color="continent",
                                    markers=True, title="Monthly Climatology by Continent"),
                            use_container_width=True)
        else:
            st.dataframe(clim_cont, use_container_width=True)
    else:
        st.info("Install `country_converter` to enable continent-level plots.")

# ----- AQ Impact (ONLY if AQ columns exist) -----
if HAS_AQ:
    with tab_aq:
        st.subheader("Environmental Impact: Air-Quality Correlations")
        aq_map = aq_map_global  # {canonical: actual_col}
        dfa = df.rename(columns=aq_map)
        aq_cols = list(aq_map.values())
        wx_cols = [c for c in ["humidity","wind_kph","wind_mph","pressure_mb","uv", temp_col,
                               "precip_mm","total_precip_mm","precipitation_mm","precipitation"]
                   if c in df.columns]
        rows = []
        for aq_canon in ["pm2_5","pm10","no2","o3","so2","co","aqi"]:
            if aq_canon not in dfa.columns: continue
            for wx in wx_cols:
                s = dfa[[aq_canon, wx]].dropna()
                if len(s) >= 100:
                    rows.append({"aq_metric": aq_canon, "weather_var": wx,
                                 "pearson_r": float(s[aq_canon].corr(s[wx])), "n": len(s)})
        if not rows:
            st.info("Air-quality columns present, but insufficient overlapping rows for correlation.")
        else:
            corr = pd.DataFrame(rows).sort_values("pearson_r", key=lambda v: v.abs(), ascending=False)
            st.dataframe(corr.head(20), use_container_width=True)
            top = corr.iloc[0]
            s = dfa[[top["aq_metric"], top["weather_var"]]].dropna()
            fig, ax = plt.subplots()
            ax.scatter(s[top["aq_metric"]], s[top["weather_var"]], s=8, alpha=0.25)
            ax.set_xlabel(top["aq_metric"].upper()); ax.set_ylabel(top["weather_var"])
            ax.set_title(f"Top Correlation: {top['aq_metric'].upper()} vs {top['weather_var']} (r={top['pearson_r']:.2f})")
            st.pyplot(fig, clear_figure=True)

# ----- Spatial -----
with tab_spatial:
    st.subheader("Spatial Analysis & Geographical Patterns")
    lat_col = next((c for c in ["lat","latitude"] if c in df.columns), None)
    lon_col = next((c for c in ["lon","longitude","lng"] if c in df.columns), None)
    if lat_col and lon_col and "location_name" in df.columns:
        city_agg = (df.groupby(["location_name","country"])[[temp_col, lat_col, lon_col]]
                      .mean().reset_index().rename(columns={temp_col:"temp_mean"}))
        st.write("City mean temperatures (sample):")
        st.dataframe(city_agg.head(20), use_container_width=True)
        if HAS_PLOTLY:
            st.plotly_chart(px.scatter_geo(city_agg, lat=lat_col, lon=lon_col, hover_name="location_name",
                                           color="temp_mean", color_continuous_scale="Turbo",
                                           title="City Mean Temperature (°C)"),
                            use_container_width=True)
    else:
        st.info("Latitude/longitude columns not found for mapping.")

    if "country" in df.columns:
        rank = df.groupby("country")[temp_col].mean().sort_values(ascending=False).reset_index()
        rank.columns = ["country", "temp_mean"]
        st.write("Country ranking by mean temperature:")
        st.dataframe(rank.head(30), use_container_width=True)

st.caption(
    "PM Accelerator mission: Break down financial barriers and achieve educational fairness. "
    "Enable 1,000+ AI products and future AI product leaders."
)
