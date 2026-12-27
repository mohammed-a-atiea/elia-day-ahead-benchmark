"""Weather features: baseline (no weather), honest (weather at t-24), perfect (weather at t)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SET = sys.argv[1]                      # baseline | honest | perfect
H = 24
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))

# ---- weather -----------------------------------------------------------------
h = json.load(open(WEATHER_CENTROID))["hourly"]
W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                 index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
for c in W.columns:
    W[c] = W[c].interpolate(limit_direction="both")
rad = np.deg2rad(W["wind_direction_100m"])
W["u100"] = -W["wind_speed_100m"] * np.sin(rad)
W["v100"] = -W["wind_speed_100m"] * np.cos(rad)
W["shear"] = W["wind_speed_100m"] - W["wind_speed_10m"]
WCOLS = ["wind_speed_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
         "relative_humidity_2m", "surface_pressure", "cloud_cover",
         "shortwave_radiation", "boundary_layer_height", "u100", "v100", "shear"]
SHIFT = {"baseline": None, "honest": H, "perfect": 0}[SET]
if SHIFT is None:
    WB = pd.DataFrame(index=df.index)
else:
    WB = W[WCOLS].shift(SHIFT).add_prefix(f"wx{SHIFT}_")
    WB = WB.ffill(limit=3)

SPLITS = {"train": ("2020-10-09", "2024-09-30 23:59:59"),
          "val": ("2024-10-01", "2025-09-30 23:59:59"),
          "test": ("2025-10-01", "2026-10-25 23:59:59")}
TARGETS = {"load_mw": "Load", "wind_mw": "Wind", "pv_mw": "PV"}


def build(y):
    d = pd.DataFrame({"y": y, "hour": df["hour_local"], "dow": df["dow_local"], "doy": df["doy"]},
                     index=df.index)
    s = d["y"].shift(H)
    f = pd.DataFrame(index=d.index)
    f["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    f["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    f["dow_sin"] = np.sin(2 * np.pi * d["dow"] / 7)
    f["dow_cos"] = np.cos(2 * np.pi * d["dow"] / 7)
    f["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    for lag in [24, 25, 26, 48, 72, 168]:
        f[f"lag{lag}"] = d["y"].shift(lag)
    f["roll24_mean"] = s.rolling(24).mean()
    f["roll24_std"] = s.rolling(24).std()
    f["roll24_max"] = s.rolling(24).max()
    f["roll24_min"] = s.rolling(24).min()
    f["roll168_mean"] = s.rolling(168).mean()
    f = f.join(WB)
    f["target"] = d["y"]
    return f


def split(f):
    return {k: f[(f.index >= pd.Timestamp(a, tz="UTC")) & (f.index <= pd.Timestamp(b, tz="UTC"))]
            for k, (a, b) in SPLITS.items()}


rows = []
for col, label in TARGETS.items():
    f = build(df[col].astype(float)).dropna()
    f = f[~f.index.isin(imputed)]
    parts = split(f)
    feats = [c for c in f.columns if c != "target"]
    Xtr, ytr = parts["train"][feats].values, parts["train"]["target"].values
    Xva, yva = parts["val"][feats].values, parts["val"]["target"].values
    Xte, yte = parts["test"][feats].values, parts["test"]["target"].values
    preds = {"Persistence": parts["test"]["lag24"].values}
    best = None
    for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        r = make_pipeline(StandardScaler(), Ridge(alpha=a))
        r.fit(Xtr, ytr)
        e = mean_squared_error(yva, r.predict(Xva)) ** 0.5
        if best is None or e < best[0]:
            best = (e, a, r)
    preds["Ridge"] = best[2].predict(Xte)
    m = make_pipeline(StandardScaler(),
                      MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-4, learning_rate_init=1e-3,
                                   max_iter=250, early_stopping=True, n_iter_no_change=12,
                                   validation_fraction=0.1, shuffle=False, random_state=42))
    m.fit(Xtr, ytr)
    preds["MLP"] = m.predict(Xte)
    rp = mean_squared_error(yte, preds["Persistence"]) ** 0.5
    for name, p in preds.items():
        rm = mean_squared_error(yte, p) ** 0.5
        rows.append({"set": SET, "target": col, "label": label, "model": name,
                     "n_features": len(feats), "n_train": len(ytr), "n_test": len(yte),
                     "RMSE_MW": round(rm, 1), "MAE_MW": round(mean_absolute_error(yte, p), 1),
                     "R2": round(r2_score(yte, p), 4), "skill": round(1 - rm / rp, 4),
                     "ridge_alpha": best[1] if name == "Ridge" else None})
out = pd.DataFrame(rows)
out.to_csv(fos.path.join(RESULTS, f"weather_{SET}.csv"), index=False)
print(out.drop(columns=["ridge_alpha"]).to_string(index=False))
