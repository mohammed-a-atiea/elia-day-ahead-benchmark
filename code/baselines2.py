"""Seasonal naive (24 and 168 h), ridge, MLP and gradient-boosted trees
on the identical protocol; saves test predictions for the covariance decomposition."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))
H = 24
LONG = {"train": ("2020-10-09", "2024-09-30 23:59:59"), "val": ("2024-10-01", "2025-09-30 23:59:59"),
        "test": ("2025-10-01", "2026-10-25 23:59:59")}
SHORT = dict(LONG); SHORT["train"] = ("2024-02-01", "2024-09-30 23:59:59")

def weather_centroid():
    h = json.load(open(WEATHER_CENTROID))["hourly"]
    W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                     index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
    for c in W.columns: W[c] = W[c].interpolate(limit_direction="both")
    rad = np.deg2rad(W["wind_direction_100m"])
    W["u100"] = -W["wind_speed_100m"]*np.sin(rad); W["v100"] = -W["wind_speed_100m"]*np.cos(rad)
    W["shear"] = W["wind_speed_100m"] - W["wind_speed_10m"]
    return W

def nwp_prevday1():
    h = json.load(open(NWP))["hourly"]
    W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                     index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
    W = W.drop(columns=[c for c in W.columns if W[c].isna().all()])
    for c in W.columns: W[c] = W[c].interpolate(limit_direction="both")
    rad = np.deg2rad(W["wind_direction_100m_previous_day1"])
    W["u100"] = -W["wind_speed_100m_previous_day1"]*np.sin(rad)
    W["v100"] = -W["wind_speed_100m_previous_day1"]*np.cos(rad)
    W["shear"] = W["wind_speed_100m_previous_day1"] - W["wind_speed_10m_previous_day1"]
    return W[[c for c in W.columns if c.endswith("previous_day1")] + ["u100","v100","shear"]].add_prefix("nwp_")

WC = ["wind_speed_100m","wind_speed_10m","wind_gusts_10m","temperature_2m","relative_humidity_2m",
      "surface_pressure","cloud_cover","shortwave_radiation","boundary_layer_height","u100","v100","shear"]
TARGETS = {"load_mw": "Load", "wind_mw": "Wind", "pv_mw": "PV"}

def build(y, wx):
    s = y.shift(H)
    f = pd.DataFrame(index=y.index)
    f["hour_sin"] = np.sin(2*np.pi*df["hour_local"]/24); f["hour_cos"] = np.cos(2*np.pi*df["hour_local"]/24)
    f["dow_sin"] = np.sin(2*np.pi*df["dow_local"]/7); f["dow_cos"] = np.cos(2*np.pi*df["dow_local"]/7)
    f["doy_sin"] = np.sin(2*np.pi*df["doy"]/365.25); f["doy_cos"] = np.cos(2*np.pi*df["doy"]/365.25)
    for lag in [24, 25, 26, 48, 72, 168]: f[f"lag{lag}"] = y.shift(lag)
    for nm, fn in [("mean", "mean"), ("std", "std"), ("max", "max"), ("min", "min")]:
        f[f"roll24_{nm}"] = getattr(s.rolling(24), fn)()
    f["roll168_mean"] = s.rolling(168).mean()
    if wx is not None: f = f.join(wx)
    f["target"] = y
    return f

rows = []
saved = {}
for setname in ("baseline", "short_nwp"):
    SP = SHORT if setname == "short_nwp" else LONG
    wx = nwp_prevday1() if setname == "short_nwp" else None
    for col, lab in TARGETS.items():
        f = build(df[col].astype(float), wx).dropna()
        f = f[~f.index.isin(imputed)]
        feats = [c for c in f.columns if c != "target"]
        tr = f[(f.index >= pd.Timestamp(SP["train"][0], tz="UTC")) & (f.index <= pd.Timestamp(SP["train"][1], tz="UTC"))]
        va = f[(f.index >= pd.Timestamp(SP["val"][0], tz="UTC")) & (f.index <= pd.Timestamp(SP["val"][1], tz="UTC"))]
        te = f[(f.index >= pd.Timestamp(SP["test"][0], tz="UTC")) & (f.index <= pd.Timestamp(SP["test"][1], tz="UTC"))]
        Xtr, ytr = tr[feats].values, tr["target"].values
        Xva, yva = va[feats].values, va["target"].values
        Xte, yte = te[feats].values, te["target"].values
        preds = {"Persistence (24 h)": te["lag24"].values, "Seasonal naive (168 h)": te["lag168"].values}
        best = None
        for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(Xtr, ytr)
            e = mean_squared_error(yva, r.predict(Xva))**0.5
            if best is None or e < best[0]: best = (e, a, r)
        preds["Ridge"] = best[2].predict(Xte)
        m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-4,
            learning_rate_init=1e-3, max_iter=250, early_stopping=True, n_iter_no_change=12,
            validation_fraction=0.1, shuffle=False, random_state=42))
        m.fit(Xtr, ytr); preds["MLP (64-32)"] = m.predict(Xte)
        g = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                          early_stopping=True, validation_fraction=0.1, random_state=42)
        g.fit(Xtr, ytr); preds["Gradient boosting"] = g.predict(Xte)
        rp = mean_squared_error(yte, preds["Persistence (24 h)"])**0.5
        for nm, p in preds.items():
            rm = mean_squared_error(yte, p)**0.5
            rows.append(dict(set=setname, target=col, label=lab, model=nm, n_features=len(feats),
                             n_train=len(ytr), n_test=len(yte), RMSE_MW=round(rm,1),
                             MAE_MW=round(mean_absolute_error(yte,p),1), R2=round(r2_score(yte,p),4),
                             skill=round(1-rm/rp,4)))
        saved[(setname, col)] = dict(preds={k: v for k, v in preds.items()}, y=yte, idx=te.index)
        print("done", setname, lab, flush=True)
r = pd.DataFrame(rows); r.to_csv(os.path.join(RESULTS, "baselines2.csv"), index=False)
np.savez_compressed(os.path.join(RESULTS, "baselines2_preds.npz"),
    **{f"{s}|{t}|{m}": v for (s, t), d in saved.items() for m, v in d["preds"].items()},
    **{f"{s}|{t}|y": d["y"] for (s, t), d in saved.items()},
    idx=list(saved[("baseline","load_mw")]["idx"].astype("int64").values))
print(r.drop(columns=["n_features","n_train","n_test"]).to_string(index=False))
