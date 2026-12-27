"""Multi-task (shared trunk) vs single-task on identical inputs, same protocol."""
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

H = 24
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))
SPLITS = {"train": ("2020-10-09", "2024-09-30 23:59:59"),
          "val": ("2024-10-01", "2025-09-30 23:59:59"),
          "test": ("2025-10-01", "2026-10-25 23:59:59")}

ceiling = df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0
day = ceiling >= 1.0
kt = pd.Series(0.0, index=df.index)
kt[day] = (df.loc[day, "pv_mw"] / ceiling[day]).clip(0.0, 1.2)
CAP_W = df["cap_wind_total_mw"]
p = (df["wind_mw"] / CAP_W).clip(0.0, None)
v_imp = pd.Series(np.where(p.values > 0, (p.values * 1701 + 27) ** (1 / 3), 0.0), index=df.index)


def curve(v):
    v = np.asarray(v, float)
    o = np.zeros_like(v)
    a = (v >= 3) & (v < 12)
    o[a] = (v[a] ** 3 - 27) / 1701.0
    o[(v >= 12) & (v < 25)] = 1.0
    return o


def base_frame():
    f = pd.DataFrame(index=df.index)
    f["hour_sin"] = np.sin(2 * np.pi * df["hour_local"] / 24)
    f["hour_cos"] = np.cos(2 * np.pi * df["hour_local"] / 24)
    f["dow_sin"] = np.sin(2 * np.pi * df["dow_local"] / 7)
    f["dow_cos"] = np.cos(2 * np.pi * df["dow_local"] / 7)
    f["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    return f


def union_features(series_map):
    f = base_frame()
    for tag, s in series_map.items():
        for lag in [24, 48, 168]:
            f[f"{tag}_lag{lag}"] = s.shift(lag)
        f[f"{tag}_roll24"] = s.shift(H).rolling(24).mean()
    return f


def split_mask(idx):
    return {k: (idx >= pd.Timestamp(a, tz="UTC")) & (idx <= pd.Timestamp(b, tz="UTC"))
            for k, (a, b) in SPLITS.items()}


def mlp():
    return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-4, learning_rate_init=1e-3,
                        max_iter=250, early_stopping=True, n_iter_no_change=12,
                        validation_fraction=0.1, shuffle=False, random_state=42)


def evaluate(name, ytrue_mw, pred_mw, mask, store):
    rm = mean_squared_error(ytrue_mw[mask], pred_mw[mask]) ** 0.5
    store.append({"target": name, "RMSE_MW": round(rm, 1),
                  "MAE_MW": round(mean_absolute_error(ytrue_mw[mask], pred_mw[mask]), 1),
                  "R2": round(r2_score(ytrue_mw[mask], pred_mw[mask]), 4), "rmse": rm})


# ---------- representation A: raw MW ----------------------------------------
series_raw = {"load": df["load_mw"].astype(float), "wind": df["wind_mw"].astype(float),
              "pv": df["pv_mw"].astype(float)}
# ---------- representation B: physics (load raw, wind implied v, pv kt) -----
series_phys = {"load": df["load_mw"].astype(float), "wind": v_imp, "pv": kt}

BACK = {
    "raw": {"load": lambda y, idx: np.asarray(y),
            "wind": lambda y, idx: np.asarray(y),
            "pv": lambda y, idx: np.asarray(y)},
    "physics": {"load": lambda y, idx: np.asarray(y),
                "wind": lambda y, idx: curve(np.clip(y, 0, 40)) * CAP_W.reindex(idx).values,
                "pv": lambda y, idx: np.clip(y, 0, 1.2) * ceiling.reindex(idx).values},
}
true_mw = {"load": df["load_mw"].astype(float), "wind": df["wind_mw"].astype(float),
           "pv": df["pv_mw"].astype(float)}

out_rows = []
ONLY = sys.argv[1] if len(sys.argv) > 1 else "all"
for tag, smap in [("raw", series_raw), ("physics", series_phys)]:
    if ONLY != "all" and ONLY != tag:
        continue
    f = union_features(smap).dropna()
    f = f[~f.index.isin(imputed)]
    y = pd.DataFrame({k: smap[k].reindex(f.index).values for k in smap}, index=f.index)
    feats = list(f.columns)
    sm = split_mask(f.index)
    tr, va, te = sm["train"], sm["val"], sm["test"]
    Xtr, Xva, Xte = f[tr].values, f[va].values, f[te].values
    idx_te = f.index[te]

    # single-task control on the SAME union inputs
    for k in smap:
        m = mlp(); m.fit(Xtr, y[k][tr].values)
        pred = BACK[tag][k](m.predict(Xte), idx_te)
        ev = []
        evaluate(k, true_mw[k].reindex(idx_te).values, pred, np.ones(len(idx_te), bool), ev)
        out_rows.append({"rep": tag, "model": "single-task MLP (union inputs)",
                         "target": k, "RMSE_MW": ev[0]["RMSE_MW"], "MAE_MW": ev[0]["MAE_MW"],
                         "R2": ev[0]["R2"], "rmse": ev[0]["rmse"]})

    # multi-task: shared trunk, three outputs
    ys = StandardScaler().fit(y[tr].values)
    Ytr = ys.transform(y[tr].values)
    mm = mlp(); mm.fit(Xtr, Ytr)
    P = ys.inverse_transform(mm.predict(Xte))
    for j, k in enumerate(smap):
        pred = BACK[tag][k](P[:, j], idx_te)
        ev = []
        evaluate(k, true_mw[k].reindex(idx_te).values, pred, np.ones(len(idx_te), bool), ev)
        out_rows.append({"rep": tag, "model": "multi-task MLP (shared trunk)",
                         "target": k, "RMSE_MW": ev[0]["RMSE_MW"], "MAE_MW": ev[0]["MAE_MW"],
                         "R2": ev[0]["R2"], "rmse": ev[0]["rmse"]})

mt = pd.DataFrame(out_rows)
# skill against the single-task MLP on the same representation
for rep_tag in mt["rep"].unique():
    base = mt[(mt.rep == rep_tag) & (mt.model.str.startswith("single"))].set_index("target")["rmse"]
    sel = mt.rep == rep_tag
    mt.loc[sel, "skill_vs_single"] = [
        1 - r.rmse / base[r.target] for r in mt[sel].itertuples()]
print(mt.drop(columns=["rmse"]).to_string(index=False))
mt.to_csv(fos.path.join(RESULTS, f"multitask_{tag}.csv"), index=False)
