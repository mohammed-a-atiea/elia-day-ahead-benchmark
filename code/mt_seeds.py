"""10-seed single- vs multi-task comparison over all 18 cells, resumable."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtlib import *

OUT = os.path.join(RESULTS, "mt_seeds.csv")
PRED = os.path.join(RESULTS, "preds_mt")
os.makedirs(PRED, exist_ok=True)
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
t_start = time.time()

# ---- weather blocks -------------------------------------------------------
def weather_frame():
    h = json.load(open(WEATHER_CENTROID))["hourly"]
    W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                     index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
    for c in W.columns:
        W[c] = W[c].interpolate(limit_direction="both")
    rad = np.deg2rad(W["wind_direction_100m"])
    W["u100"] = -W["wind_speed_100m"] * np.sin(rad)
    W["v100"] = -W["wind_speed_100m"] * np.cos(rad)
    W["shear"] = W["wind_speed_100m"] - W["wind_speed_10m"]
    return W

def nwp_frame():
    h = json.load(open(NWP))["hourly"]
    W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                     index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
    W = W.drop(columns=[c for c in W.columns if W[c].isna().all()])
    for c in W.columns:
        W[c] = W[c].interpolate(limit_direction="both")
    rad = np.deg2rad(W["wind_direction_100m_previous_day1"])
    W["u100"] = -W["wind_speed_100m_previous_day1"] * np.sin(rad)
    W["v100"] = -W["wind_speed_100m_previous_day1"] * np.cos(rad)
    W["shear"] = W["wind_speed_100m_previous_day1"] - W["wind_speed_10m_previous_day1"]
    return W[[c for c in W.columns if c.endswith("previous_day1")] + ["u100", "v100", "shear"]].add_prefix("nwp_")

WC = ["wind_speed_100m","wind_speed_10m","wind_gusts_10m","temperature_2m","relative_humidity_2m",
      "surface_pressure","cloud_cover","shortwave_radiation","boundary_layer_height","u100","v100","shear"]
SHORT = {"train": ("2024-02-01", "2024-09-30 23:59:59"), "val": ("2024-10-01", "2025-09-30 23:59:59"),
         "test": ("2025-10-01", "2026-10-25 23:59:59")}
LONG = dict(SPLITS)

def build(setname):
    SPLITS.clear()
    if setname in ("short_base", "short_nwp"):
        SPLITS.update(SHORT)
    else:
        SPLITS.update(LONG)
    smap = series_phys if setname == "physics" else series_raw
    tag = "physics" if setname == "physics" else "raw"
    f = union_features(smap)
    if setname == "short_nwp":
        f = f.join(nwp_frame())
    elif setname in ("honest", "perfect"):
        SH = 24 if setname == "honest" else 0
        f = f.join(weather_frame()[WC].shift(SH).add_prefix(f"wx{SH}_").ffill(limit=3))
    f = f.dropna()
    f = f[~f.index.isin(imputed)]
    y = pd.DataFrame({k: smap[k].reindex(f.index).values for k in smap}, index=f.index)
    sm = split_mask(f.index)
    tr, va, te = sm["train"], sm["val"], sm["test"]
    xs = StandardScaler().fit(f[tr].values)
    Xtr, Xva, Xte = xs.transform(f[tr].values), xs.transform(f[va].values), xs.transform(f[te].values)
    ys = StandardScaler().fit(y[tr].values)
    Ytr, Yva = ys.transform(y[tr].values), ys.transform(y[va].values)
    idx = f.index[te]
    ytrue = np.column_stack([true_mw[k].reindex(idx).values for k in smap])
    return dict(Xtr=Xtr, Xva=Xva, Xte=Xte, Ytr=Ytr, Yva=Yva, ys=ys, idx=idx,
                ytrue=ytrue, keys=list(smap), tag=tag)

SETS = ["raw", "physics", "short_base", "short_nwp", "honest", "perfect"]
SEEDS = list(range(10))
done = set()
if os.path.exists(OUT):
    d = pd.read_csv(OUT)
    done = {(r.set, int(r.seed)) for r in d.itertuples()}
rows = []
cache = {}
for s in SETS:
    for sd in SEEDS:
        if (s, sd) in done:
            continue
        if time.time() - t_start > BUDGET:
            print("budget reached", flush=True)
            if rows:
                pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            sys.exit(0)
        if s not in cache:
            cache[s] = build(s)
        b = cache[s]
        ys, idx, tag = b["ys"], b["idx"], b["tag"]
        P = np.zeros((len(idx), 3)); S = np.zeros((len(idx), 3))
        for j, k in enumerate(b["keys"]):
            net = train_mlp(b["Xtr"], b["Ytr"][:, [j]], b["Xva"], b["Yva"][:, [j]], seed=sd)
            S[:, j] = BACK[tag][k](net(b["Xte"])[:, 0] * ys.scale_[j] + ys.mean_[j], idx)
        mt = train_mlp(b["Xtr"], b["Ytr"], b["Xva"], b["Yva"], seed=sd)
        Pm = ys.inverse_transform(mt(b["Xte"]))
        for j, k in enumerate(b["keys"]):
            P[:, j] = BACK[tag][k](Pm[:, j], idx)
        np.savez_compressed(f"{PRED}/{s}_{sd}.npz", single=S, multi=P, ytrue=b["ytrue"],
                            idx=idx.astype("int64").values)
        for j, k in enumerate(b["keys"]):
            yt = b["ytrue"][:, j]
            for lab, arr in (("single-task", S), ("multi-task", P)):
                rm = float(np.sqrt(np.mean((yt - arr[:, j]) ** 2)))
                ma = float(np.mean(np.abs(yt - arr[:, j])))
                rows.append(dict(set=s, seed=sd, model=lab, target=k, rmse=rm, mae=ma))
        print("done", s, sd, flush=True)
if rows:
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
print("rows written", len(rows), flush=True)
