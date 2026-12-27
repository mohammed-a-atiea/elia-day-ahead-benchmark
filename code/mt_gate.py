import os
"""Multi-task grid at the gate-closure origin, resumable.

Sets: raw (load, wind, pv in MW), physics (load MW, wind as implied 100 m speed, pv as clear-sky
index), and the same two with the NWP block joined. Each set is run for 10 seeds; each seed trains
three single-task nets and one multi-task net with the SAME function, budget and selection rule.
Predictions are saved per (set, seed) for the two-dimensional bootstrap.
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
OUT = f"{G}/results/mt_gate.csv"
PRED = f"{G}/results/mt_preds"
os.makedirs(PRED, exist_ok=True)
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
t0 = time.time()

F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
def block(k):
    return [f"{k}_{s}" for s in ["L0", "L1", "L2", "L24", "L48", "L168",
                                 "r24mean", "r24std", "r24max", "r24min", "r168mean"]]

ceiling = F["kt_L0"]  # placeholder, not used
# physics back-transformation needs capacity and the clear-sky envelope at the target hour;
# both are carried in the frame as kt/ windv blocks only at L, so the envelope is rebuilt here.
ALIGNED = f"{G}/data/elia_aligned_hourly.csv"
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
capw = df["cap_wind_total_mw"].reindex(pd.to_datetime(F.ts, utc=True)).values
env = (df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0).reindex(pd.to_datetime(F.ts, utc=True)).values

def curve(v):
    v = np.asarray(v, float); o = np.zeros_like(v)
    a = (v >= 3) & (v < 12); o[a] = (v[a] ** 3 - 27) / 1701.0
    o[(v >= 12) & (v < 25)] = 1.0
    return o

SERIES = {"load": ("load", "y_load"), "wind": ("wind", "y_wind"), "pv": ("pv", "y_pv")}
PHYS = {"load": ("load", "y_load"), "wind": ("windv", "windv_t"), "pv": ("kt", "kt_t")}
SPL = {"train": ("2024-03-15", "2024-09-30"), "val": ("2024-10-01", "2025-09-30"),
       "test": ("2025-10-01", "2026-10-25")}
SPL_LONG = dict(SPL); SPL_LONG["train"] = ("2020-10-09", "2024-09-30")

H1, H2 = 32, 16
EPOCHS, LR, BATCH = 200, 3e-3, 256

def train_net(Xtr, Ytr, Xva, Yva, seed):
    rng = np.random.default_rng(seed)
    n, d = Xtr.shape; k = Ytr.shape[1]
    W1 = rng.normal(0, 1/np.sqrt(d), (d, H1)); b1 = np.zeros(H1)
    W2 = rng.normal(0, 1/np.sqrt(H1), (H1, H2)); b2 = np.zeros(H2)
    W3 = rng.normal(0, 1/np.sqrt(H2), (H2, k)); b3 = np.zeros(k)
    ps = [W1, b1, W2, b2, W3, b3]; m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    t = 0; best = (np.inf, None)
    for ep in range(EPOCHS):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = idx[s:s+BATCH]; x, y = Xtr[b], Ytr[b]
            a1 = np.tanh(x @ W1 + b1); a2 = np.tanh(a1 @ W2 + b2); out = a2 @ W3 + b3
            g3 = 2*(out-y)/out.size
            gW3 = a2.T @ g3; gb3 = g3.sum(0)
            g2 = (g3 @ W3.T)*(1-a2**2); gW2 = a1.T @ g2; gb2 = g2.sum(0)
            g1 = (g2 @ W2.T)*(1-a1**2); gW1 = x.T @ g1; gb1 = g1.sum(0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]; t += 1
            for i, (p, g) in enumerate(zip(ps, grads)):
                m[i] = 0.9*m[i]+0.1*g; v[i] = 0.999*v[i]+0.001*g*g
                p -= LR*(m[i]/(1-0.9**t))/(np.sqrt(v[i]/(1-0.999**t))+1e-8)
        a1 = Xva @ W1 + b1; a2 = np.tanh(np.tanh(a1) @ W2 + b2)
        vl = float(np.mean((a2 @ W3 + b3 - Yva)**2))
        if vl < best[0]:
            best = (vl, [p.copy() for p in ps])
    W1, b1, W2, b2, W3, b3 = best[1]
    return lambda X: np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3

def build(setname):
    smap = PHYS if setname.startswith("phys") else SERIES
    cols = list(CAL)
    for k in smap:
        cols += block(smap[k][0])
    if setname.endswith("nwp"):
        cols += NWP
    X = F[cols].values
    y = np.column_stack([F[smap[k][1]].values for k in smap])
    S = SPL if setname.endswith("nwp") else SPL_LONG
    m = {s: ((F.delivery_day >= a) & (F.delivery_day <= b)).values for s, (a, b) in S.items()}
    xs = StandardScaler().fit(X[m["train"]]); ys = StandardScaler().fit(y[m["train"]])
    return dict(Xtr=xs.transform(X[m["train"]]), Xva=xs.transform(X[m["val"]]), Xte=xs.transform(X[m["test"]]),
                Ytr=ys.transform(y[m["train"]]), Yva=ys.transform(y[m["val"]]), ys=ys,
                idx=F.loc[m["test"], "ts"].values, ytrue=y[m["test"]], keys=list(smap), tag=setname,
                capw=capw[m["test"]], env=env[m["test"]])

def back(tag, k, val, b):
    if tag.startswith("phys") and k == "wind":
        return curve(np.clip(val, 0, 40)) * b["capw"]
    if tag.startswith("phys") and k == "pv":
        return np.clip(val, 0, 1.2) * b["env"]
    return val

SETS = ["raw", "phys", "raw_nwp", "phys_nwp"]
SEEDS = list(range(10))
done = set()
if os.path.exists(OUT):
    d = pd.read_csv(OUT); done = {(r.set, int(r.seed)) for r in d.itertuples()}
rows = []
cache = {}
for s in SETS:
    for sd in SEEDS:
        if (s, sd) in done:
            continue
        if time.time() - t0 > BUDGET:
            print("budget reached", flush=True)
            break
        if s not in cache:
            cache[s] = build(s)
        b = cache[s]
        ys, tag, keys = b["ys"], b["tag"], b["keys"]
        S = np.zeros((len(b["idx"]), 3)); P = np.zeros((len(b["idx"]), 3))
        for j, k in enumerate(keys):
            net = train_net(b["Xtr"], b["Ytr"][:, [j]], b["Xva"], b["Yva"][:, [j]], sd)
            S[:, j] = back(tag, k, net(b["Xte"])[:, 0]*ys.scale_[j] + ys.mean_[j], b)
        mt = train_net(b["Xtr"], b["Ytr"], b["Xva"], b["Yva"], sd)
        Pm = ys.inverse_transform(mt(b["Xte"]))
        for j, k in enumerate(keys):
            P[:, j] = back(tag, k, Pm[:, j], b)
        # NOTE: single/multi are back-transformed to MW; ytrue stays in training-target units
        # (MW for load, m/s for the implied wind speed, dimensionless for the clear-sky index).
        # Score from rescore_phys.py, never from ytrue against these arrays for the physics sets.
        np.savez_compressed(f"{PRED}/{s}_{sd}.npz", single=S, multi=P, ytrue=b["ytrue"], idx=b["idx"])
        for j, k in enumerate(keys):
            yt = b["ytrue"][:, j]
            for lab, arr in (("single-task", S), ("multi-task", P)):
                rows.append(dict(set=s, seed=sd, model=lab, target=k,
                                 rmse=float(np.sqrt(np.mean((yt-arr[:, j])**2))),
                                 mae=float(np.mean(np.abs(yt-arr[:, j])))))
        print("done", s, sd, flush=True)
    else:
        continue
    break
if rows:
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
print("rows written", len(rows), flush=True)
