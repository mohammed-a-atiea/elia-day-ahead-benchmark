import os, sys
"""Neural confirmation of the spatial wind sensitivity, same net and budget as the main grid."""
import json
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
blk = lambda k: [f"{k}_{s}" for s in ["L0","L1","L2","L24","L48","L168","r24mean","r24std","r24max","r24min","r168mean"]]
mask = lambda a, b: ((F.delivery_day >= a) & (F.delivery_day <= b)).values
pts = ["offshore_51.50_3.00", "offshore_51.50_2.60", "onshore_51.05_3.72", "onshore_50.45_4.85"]
for name in pts:
    per_run = {}
    for line in open(f"{G}/data/spatial/{name}.jsonl"):
        r = json.loads(line)
        per_run[pd.Timestamp(r["run"]).date()] = pd.Series(
            r["wind_speed_100m"], index=pd.to_datetime(r["time"], utc=True))
    _tsu = pd.to_datetime(F.ts, utc=True)
    _loc = pd.Series(_tsu).dt.tz_convert("Europe/Brussels")
    # calendar arithmetic on the local date, so a daylight-saving transition cannot shift it
    _prev = _loc.dt.date.map(lambda d: d - pd.Timedelta(days=1))
    F[name] = [np.nan if per_run.get(p) is None else float(per_run[p].get(t, np.nan))
               for t, p in zip(_tsu, _prev)]
cap = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
cap.index = pd.to_datetime(cap.index, utc=True); ts = pd.to_datetime(F.ts, utc=True)
off = cap["cap_wind_off_mw"].reindex(ts).values; on = cap["cap_wind_on_mw"].reindex(ts).values
w_off = off / (off + on); w_on = 1 - w_off
F["ws_weighted"] = w_off * 0.5 * (F[pts[0]] + F[pts[1]]) + w_on * 0.5 * (F[pts[2]] + F[pts[3]])
allp = F[["wind_speed_100m"] + pts]; F["ws_spread"] = allp.max(axis=1) - allp.min(axis=1)
DESIGN = sys.argv[1] if len(sys.argv) > 1 else "union"
CLEAN = len(sys.argv) > 2 and sys.argv[2] == "clean"
BLOCKS = CAL + (blk("load") + blk("wind") + blk("pv") if DESIGN == "union" else blk("wind"))
VAR = {"centroid": NWP, "fivepoint": NWP + pts,
       "weighted": [c for c in NWP if c != "wind_speed_100m"] + ["ws_weighted", "ws_spread"]}
cov = F[pts].notna().all(axis=1).values
tr = mask("2024-03-15", "2024-09-30") & F.nwp_ok.values & cov
va = mask("2024-10-01", "2025-09-30") & F.nwp_ok.values & cov
te = mask("2025-10-01", "2026-10-25") & F.nwp_ok.values & cov
_mis = (pd.to_datetime(F.ts, utc=True).dt.strftime("%Y-%m-%d").values != F.delivery_day.astype(str).values)
if CLEAN:
    te = te & ~_mis
    print("clean mode: %d test hours kept" % int(te.sum()))
y = F.y_wind.values
H1, H2, EPOCHS, LR, BATCH = 32, 16, 200, 3e-3, 256
def train_net(Xtr, Ytr, Xva, Yva, seed):
    rng = np.random.default_rng(seed); n, d = Xtr.shape; k = Ytr.shape[1]
    W1 = rng.normal(0, 1/np.sqrt(d), (d, H1)); b1 = np.zeros(H1)
    W2 = rng.normal(0, 1/np.sqrt(H1), (H1, H2)); b2 = np.zeros(H2)
    W3 = rng.normal(0, 1/np.sqrt(H2), (H2, k)); b3 = np.zeros(k)
    ps = [W1, b1, W2, b2, W3, b3]; m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    t = 0; best = (np.inf, None)
    for ep in range(EPOCHS):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = idx[s:s+BATCH]; x, yy = Xtr[b], Ytr[b]
            a1 = np.tanh(x @ W1 + b1); a2 = np.tanh(a1 @ W2 + b2); out = a2 @ W3 + b3
            g3 = 2*(out-yy)/out.size
            gW3 = a2.T @ g3; gb3 = g3.sum(0); g2 = (g3 @ W3.T)*(1-a2**2)
            gW2 = a1.T @ g2; gb2 = g2.sum(0); g1 = (g2 @ W2.T)*(1-a1**2)
            gW1 = x.T @ g1; gb1 = g1.sum(0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]; t += 1
            for i, (p, g) in enumerate(zip(ps, grads)):
                m[i] = 0.9*m[i]+0.1*g; v[i] = 0.999*v[i]+0.001*g*g
                p -= LR*(m[i]/(1-0.9**t))/(np.sqrt(v[i]/(1-0.999**t))+1e-8)
        a1 = Xva @ W1 + b1; a2 = np.tanh(np.tanh(a1) @ W2 + b2)
        vl = float(np.mean((a2 @ W3 + b3 - Yva)**2))
        if vl < best[0]: best = (vl, [p.copy() for p in ps])
    W1, b1, W2, b2, W3, b3 = best[1]
    return lambda X: np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3
rows = []
PRED = {"ytrue": y[te]}
for name, cols in VAR.items():
    X = F[BLOCKS + cols].values
    xs = StandardScaler().fit(X[tr]); ys = StandardScaler().fit(y[tr][:, None])
    r = []
    P = []
    for sd in range(10):
        net = train_net(xs.transform(X[tr]), ys.transform(y[tr][:, None]),
                        xs.transform(X[va]), ys.transform(y[va][:, None]), sd)
        p = ys.inverse_transform(net(xs.transform(X[te])))[:, 0]
        r.append(np.sqrt(np.mean((y[te] - p) ** 2)))
        P.append(p)
    PRED[name] = np.array(P)
    rows.append(dict(variant=name, rmse_mean=float(np.mean(r)), rmse_sd=float(np.std(r)),
                     best=float(np.min(r)), worst=float(np.max(r))))
    print(name, rows[-1], flush=True)
R = pd.DataFrame(rows); R["delta_vs_centroid"] = R.rmse_mean - R.loc[R.variant == "centroid", "rmse_mean"].iloc[0]
print(R.round(1).to_string(index=False))
np.savez(f"{G}/results/spatial_preds_nn_" + DESIGN + ("_clean" if CLEAN else "") + ".npz", **PRED)
R.to_csv(f"{G}/results/spatial_wind_nn_" + DESIGN + ("_clean" if CLEAN else "") + ".csv", index=False)
