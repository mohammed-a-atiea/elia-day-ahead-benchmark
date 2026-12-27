"""24h-ahead forecasting pipeline: persistence / ridge / MLP per target, plus
physical-feasibility checks. Every feature at time t comes from t-24 or earlier."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

H = 24
SRC = ALIGNED
TARGETS = {"load_mw": "Load", "wind_mw": "Wind", "pv_mw": "PV"}

df = pd.read_csv(SRC, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
report = json.load(open(DATASET_REPORT))
imputed_ts = set(pd.to_datetime(report["imputed_timestamps"], utc=True))


def build(y, hour, dow, doy):
    d = pd.DataFrame({"y": y, "hour": hour, "dow": dow, "doy": doy}, index=y.index)
    s = d["y"].shift(H)                      # value at t-H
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
    f["target"] = d["y"]
    return f


SPLITS = {
    "train": ("2020-10-09", "2024-09-30 23:59:59"),
    "val": ("2024-10-01", "2025-09-30 23:59:59"),
    "test": ("2025-10-01", "2026-10-25 23:59:59"),
}

results, curves, preds_store = [], {}, {}
for col, label in TARGETS.items():
    y = df[col].astype(float)
    f = build(y, df["hour_local"], df["dow_local"], df["doy"]).dropna()
    keep = ~f.index.isin(imputed_ts)
    f = f[keep]
    feats = [c for c in f.columns if c != "target"]

    parts = {}
    for name, (a, b) in SPLITS.items():
        m = (f.index >= pd.Timestamp(a, tz="UTC")) & (f.index <= pd.Timestamp(b, tz="UTC"))
        parts[name] = f[m]
    Xtr, ytr = parts["train"][feats].values, parts["train"]["target"].values
    Xva, yva = parts["val"][feats].values, parts["val"]["target"].values
    Xte, yte = parts["test"][feats].values, parts["test"]["target"].values
    assert parts["train"].index.max() < parts["val"].index.min() < parts["val"].index.max() < parts["test"].index.min()

    models = {}
    models["Persistence"] = (None, parts["test"]["lag24"].values)

    best = None
    for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        r = make_pipeline(StandardScaler(), Ridge(alpha=a))
        r.fit(Xtr, ytr)
        v = mean_squared_error(yva, r.predict(Xva)) ** 0.5
        if best is None or v < best[0]:
            best = (v, a, r)
    models["Ridge"] = (best[1], best[2].predict(Xte))

    mlp = make_pipeline(StandardScaler(),
                        MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                     alpha=1e-4, learning_rate_init=1e-3, max_iter=300,
                                     early_stopping=True, n_iter_no_change=15,
                                     validation_fraction=0.1, shuffle=False, random_state=42))
    mlp.fit(Xtr, ytr)
    models["MLP"] = ("(64,32)", mlp.predict(Xte))

    p24 = parts["test"]["lag24"].values
    rmse_p = mean_squared_error(yte, p24) ** 0.5
    for name, (hp, pred) in models.items():
        rmse = mean_squared_error(yte, pred) ** 0.5
        results.append({
            "target": col, "label": label, "model": name, "hyper": hp,
            "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte),
            "RMSE_MW": round(rmse, 1), "MAE_MW": round(mean_absolute_error(yte, pred), 1),
            "R2": round(r2_score(yte, pred), 4),
            "skill_vs_persistence": round(1 - rmse / rmse_p, 4),
            "bias_MW": round(float(np.mean(pred - yte)), 1),
        })
        curves.setdefault(col, {})[name] = pred
    preds_store[col] = {"test_index": parts["test"].index, "y": yte, **curves[col]}

    print(f"{label}: n_train={len(ytr)} n_val={len(yva)} n_test={len(yte)} "
          f"ridge_alpha={best[1]} mlp_iters={mlp.named_steps['mlpregressor'].n_iter_}")

res = pd.DataFrame(results)
res.to_csv(os.path.join(RESULTS, "results_table.csv"), index=False)
print("\n" + res.to_string(index=False))

# ---------------- physical feasibility ----------------------------------------
feas = {}
env_pv = df["cap_pv_mw"] * df["ghi_clear_wm2"] / 1000.0
day = df["ghi_clear_wm2"] > 0
ex_pv = df["pv_mw"] > env_pv
feas["pv_hours_daylight"] = int(day.sum())
feas["pv_hours_above_clearsky_envelope"] = int((ex_pv & day).sum())
feas["pv_pct_daylight"] = round(100 * (ex_pv & day).sum() / day.sum(), 3)
ratio_pv = (df["pv_mw"] / env_pv)[day]
feas["pv_max_ratio_to_envelope"] = round(float(ratio_pv.max()), 3)
feas["pv_p99_ratio"] = round(float(ratio_pv.quantile(0.99)), 3)


def power_curve(v):
    v = np.asarray(v, float)
    out = np.zeros_like(v)
    a = (v >= 3) & (v < 12)
    out[a] = (v[a] ** 3 - 27) / (1728 - 27)
    out[(v >= 12) & (v < 25)] = 1.0
    return out


env_wind = (df["cap_wind_on_mw"] * power_curve(df["era5_ws100_on"])
            + df["cap_wind_off_mw"] * power_curve(df["era5_ws100_off"]))
ex_w = df["wind_mw"] > env_wind
feas["wind_hours"] = len(df)
feas["wind_hours_above_power_curve"] = int(ex_w.sum())
feas["wind_pct"] = round(100 * ex_w.mean(), 3)
ratio_w = df["wind_mw"] / env_wind.replace(0, np.nan)
feas["wind_max_ratio_to_curve"] = round(float(ratio_w.max()), 3)
feas["wind_hours_above_installed_capacity"] = int((df["wind_mw"] > df["cap_wind_total_mw"]).sum())
feas["wind_max_mw"] = float(df["wind_mw"].max())
feas["cap_wind_last_mw"] = float(df["cap_wind_total_mw"].iloc[-1])

net = df["net_load_mw"]
ramp = net.diff().dropna()
feas["net_load_ramp_MW_per_h"] = {
    "mean": round(float(ramp.mean()), 1), "std": round(float(ramp.std()), 1),
    **{f"p{q}": round(float(ramp.quantile(q / 100)), 1) for q in [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]},
    "min": round(float(ramp.min()), 1), "max": round(float(ramp.max()), 1),
    "abs_p95": round(float(ramp.abs().quantile(0.95)), 1),
    "abs_p99": round(float(ramp.abs().quantile(0.99)), 1),
    "hours_abs_gt_500": int((ramp.abs() > 500).sum()),
    "hours_abs_gt_1000": int((ramp.abs() > 1000).sum()),
    "hours_abs_gt_2000": int((ramp.abs() > 2000).sum()),
    "n_hours": int(len(ramp)),
}
json.dump(feas, open(os.path.join(RESULTS, "feasibility.json"), "w"), indent=2)
print("\n" + json.dumps(feas, indent=2))
np.save(os.path.join(RESULTS, "preds.npy"), np.array([1]))
import pickle
pickle.dump(preds_store, open(os.path.join(RESULTS, "preds.pkl"), "wb"))
