"""Physics-informed representations + multi-task model, same protocol as the baseline.

PV   : forecast clear-sky index kt = PV / ceiling, map back through the ceiling.
Wind : forecast implied wind speed from an aggregate fleet power curve, map back.
Load : unchanged (no physics representation).
"""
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
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))

SPLITS = {"train": ("2020-10-09", "2024-09-30 23:59:59"),
          "val": ("2024-10-01", "2025-09-30 23:59:59"),
          "test": ("2025-10-01", "2026-10-25 23:59:59")}

# ---------------- representations -------------------------------------------
ceiling = df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0   # MW
day = ceiling >= 1.0
kt = pd.Series(0.0, index=df.index)
kt[day] = (df.loc[day, "pv_mw"] / ceiling[day]).clip(0.0, 1.2)

CAP_W = df["cap_wind_total_mw"]
p = (df["wind_mw"] / CAP_W).clip(0.0, None)


def curve(v):
    v = np.asarray(v, float)
    o = np.zeros_like(v)
    a = (v >= 3) & (v < 12)
    o[a] = (v[a] ** 3 - 27) / (1728 - 27)
    o[(v >= 12) & (v < 25)] = 1.0
    return o


def inv_curve(pp):
    pp = np.asarray(pp, float)
    out = np.zeros_like(pp)
    m = pp > 0
    out[m] = (pp[m] * 1701.0 + 27.0) ** (1.0 / 3.0)
    out[pp >= 1.0] = 12.0          # at/above rated: censored high
    return out


v_imp = pd.Series(inv_curve(p.values), index=df.index)
cens_low = int((p <= 0).sum())
cens_high = int((p >= 1.0).sum())
print(f"wind: p==0 hours {cens_low} ({100*cens_low/len(p):.1f}%), p>=1 hours {cens_high}, "
      f"max p {p.max():.3f}, implied v range {v_imp.min():.2f}-{v_imp.max():.2f}")

feat_extra = {"ceiling": ceiling, "capw": CAP_W}


def build(y, extra=None):
    d = pd.DataFrame({"y": y, "hour": df["hour_local"], "dow": df["dow_local"],
                      "doy": df["doy"]}, index=df.index)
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
    if extra is not None:
        for k, v in extra.items():
            f[k] = v
    f["target"] = d["y"]
    return f


def split(f):
    out = {}
    for name, (a, b) in SPLITS.items():
        m = (f.index >= pd.Timestamp(a, tz="UTC")) & (f.index <= pd.Timestamp(b, tz="UTC"))
        out[name] = f[m]
    return out


def run(name, series, extra, back, mask_target=None):
    """Fit persistence / ridge / MLP on `series`; `back` maps predictions to MW."""
    f = build(series, extra).dropna()
    f = f[~f.index.isin(imputed)]
    parts = split(f)
    feats = [c for c in f.columns if c != "target"]
    Xtr, ytr = parts["train"][feats].values, parts["train"]["target"].values
    Xva, yva = parts["val"][feats].values, parts["val"]["target"].values
    Xte = parts["test"][feats].values
    yte_t = parts["test"]["target"].values
    idx = parts["test"].index
    yte_mw = back(yte_t, idx)
    mask = np.ones(len(idx), bool) if mask_target is None else mask_target(idx)

    res = {}
    preds = {"Persistence": parts["test"]["lag24"].values}
    best = None
    for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        r = make_pipeline(StandardScaler(), Ridge(alpha=a))
        r.fit(Xtr, ytr)
        e = mean_squared_error(yva, r.predict(Xva)) ** 0.5
        if best is None or e < best[0]:
            best = (e, a, r)
    preds["Ridge"] = best[2].predict(Xte)
    mlp = make_pipeline(StandardScaler(),
                        MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-4,
                                     learning_rate_init=1e-3, max_iter=300,
                                     early_stopping=True, n_iter_no_change=15,
                                     validation_fraction=0.1, shuffle=False, random_state=42))
    mlp.fit(Xtr, ytr)
    preds["MLP"] = mlp.predict(Xte)

    for mname, pt in preds.items():
        pmw = back(pt, idx)
        rmse = mean_squared_error(yte_mw[mask], pmw[mask]) ** 0.5
        row = {"target": name, "model": mname,
               "RMSE_MW": round(rmse, 1),
               "MAE_MW": round(mean_absolute_error(yte_mw[mask], pmw[mask]), 1),
               "R2": round(r2_score(yte_mw[mask], pmw[mask]), 4),
               "space_RMSE": round(mean_squared_error(yte_t[mask], pt[mask]) ** 0.5, 4),
               "space_MAE": round(mean_absolute_error(yte_t[mask], pt[mask]), 4)}
        res[mname] = row
    rmse_p = res["Persistence"]["RMSE_MW"]
    for mname in res:
        res[mname]["skill"] = round(1 - res[mname]["RMSE_MW"] / rmse_p, 4)
    return res, {"ridge_alpha": best[1], "n_train": len(ytr), "n_test": len(idx)}


rows = []


def add(name, res, note=""):
    for m, r in res.items():
        rows.append({**r, "rep": name, "note": note})


# ---- load: unchanged representation -----------------------------------------
back_load = lambda y, idx: y
r_load, info_load = run("load_mw", df["load_mw"].astype(float), None, back_load)
add("raw", r_load)
print("load done", info_load)

# ---- PV: raw MW vs clear-sky index ------------------------------------------
day_mask = lambda idx: (ceiling.reindex(idx).values >= 1.0)
r_pv_raw, info_pv1 = run("pv_mw", df["pv_mw"].astype(float), None, lambda y, i: y, mask_target=day_mask)
add("raw", r_pv_raw)
back_pv = lambda y, idx: np.clip(y, 0, 1.2) * ceiling.reindex(idx).values
r_pv_kt, info_pv2 = run("pv_kt", kt, None, back_pv, mask_target=day_mask)
add("kt", r_pv_kt)
print("pv done", info_pv1, info_pv2)

# ---- wind: raw MW vs implied speed ------------------------------------------
r_w_raw, info_w1 = run("wind_mw", df["wind_mw"].astype(float), None, lambda y, i: y)
add("raw", r_w_raw)
back_w = lambda y, idx: curve(np.clip(y, 0, 40)) * CAP_W.reindex(idx).values
r_w_v, info_w2 = run("wind_v", v_imp, None, back_w)
add("v", r_w_v)
print("wind done", info_w1, info_w2)

res_df = pd.DataFrame(rows)
print("\n=== per-target representations ===")
print(res_df[["target", "rep", "model", "RMSE_MW", "MAE_MW", "R2", "skill",
              "space_RMSE", "space_MAE"]].to_string(index=False))
res_df.to_csv(os.path.join(RESULTS, "physics_results.csv"), index=False)
json.dump({"cens_low": cens_low, "cens_high": cens_high, "max_p": float(p.max()),
           "v_implied_max": float(v_imp.max())}, open(os.path.join(RESULTS, "wind_censoring.json"), "w"))
