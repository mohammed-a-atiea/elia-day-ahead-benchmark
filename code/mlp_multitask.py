"""Second implementation of the interaction: a multi-output scikit-learn MLP whose hidden layers are
shared exactly as the numpy trunk of Section 4.4 shares them, with the same architecture and budget as
the single-task MLPs already fitted.

Writes results/mlp_multitask.csv: one row per representation, kind, target and seed, with the
root-mean-square error in MW. The kinds are multi (the shared trunk on all three targets), multi_pv_mw
(that trunk's photovoltaic output mapped back to megawatts), multi_index (its clear-sky index) and
pv_single (a single-task network on the same target and budget). Twelve seeds. Idempotent: it skips
cells already in the file, so an interrupted run can be resumed.
"""
import os
import numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys
_G = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _G
SEEDS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 42, 2026]
OUT = f"{G}/results/mlp_multitask.csv"
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
blk = lambda k: [f"{k}_{s}" for s in ["L0","L1","L2","L24","L48","L168","r24mean","r24std","r24max","r24min","r168mean"]]
mask = lambda a, b: ((F.delivery_day >= a) & (F.delivery_day <= b)).values
tr, va, te = mask("2020-10-09", "2024-09-30"), mask("2024-10-01", "2025-09-30"), mask("2025-10-01", "2026-10-25")
df = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True); tidx = pd.to_datetime(F.ts, utc=True)
env = (df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0).reindex(tidx).values
def net(sd):
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
        alpha=1e-4, learning_rate_init=1e-3, max_iter=2000, early_stopping=True, n_iter_no_change=15,
        validation_fraction=0.1, shuffle=False, random_state=sd))
SPEC = {"phys": (["load", "windv", "kt"], ["y_load", "windv_t", "kt_t"]),
        "raw": (["load", "wind", "pv"], ["y_load", "y_wind", "y_pv"])}
done = set()
if os.path.exists(OUT):
    d = pd.read_csv(OUT); done = {(r.rep, r.kind, int(r.seed)) for r in d.itertuples()}
rows = []
for rep, (ks, tcols) in SPEC.items():
    X = F[CAL + sum([blk(k) for k in ks], [])].values
    Y = F[tcols].values
    for sd in SEEDS:
        jobs = []
        if (rep, "multi", sd) not in done: jobs.append("multi")
        if rep == "raw" and (rep, "pv_single", sd) not in done: jobs.append("pv_single")
        if rep == "phys" and (rep, "pv_single", sd) not in done: jobs.append("pv_single_phys")
        for kind in jobs:
            mu, sg = Y[tr].mean(0), Y[tr].std(0)
            if kind == "multi":
                m = net(sd).fit(X[tr], (Y[tr] - mu) / sg); P = m.predict(X[te]) * sg + mu
                for j, k in enumerate(ks):
                    rows.append(dict(rep=rep, kind="multi", target=k, seed=sd ,
                                     rmse_mw=float(np.sqrt(np.mean((F[tcols[j]].values[te] - P[:, j]) ** 2))) if k == "load" else np.nan))
                    if k in ("pv", "kt"):
                        pmw = np.clip(P[:, j], 0, 1.2) * env[te] if rep == "phys" else P[:, j]
                        rows.append(dict(rep=rep, kind="multi_pv_mw", target="pv", seed=sd ,
                                         rmse_mw=float(np.sqrt(np.mean((F.y_pv.values[te] - pmw) ** 2)))))
                        rows.append(dict(rep=rep, kind="multi_index", target="kt", seed=sd ,
                                         rmse_mw=float(np.sqrt(np.mean((F.kt_t.values[te] - np.clip(P[:, j], 0, 1.2)) ** 2)))))
            elif kind == "pv_single_phys":
                yv = F.kt_t.values
                m = net(sd).fit(X[tr], (yv[tr] - yv[tr].mean()) / yv[tr].std())
                kh = m.predict(X[te]) * yv[tr].std() + yv[tr].mean()
                rows.append(dict(rep=rep, kind="pv_single", target="pv", seed=sd ,
                                 rmse_mw=float(np.sqrt(np.mean((F.y_pv.values[te] - np.clip(kh, 0, 1.2) * env[te]) ** 2)))))
            else:
                yv = F.y_pv.values
                m = net(sd).fit(X[tr], ((yv[tr] - yv[tr].mean()) / yv[tr].std())); p = m.predict(X[te]) * yv[tr].std() + yv[tr].mean()
                rows.append(dict(rep=rep, kind="pv_single", target="pv", seed=sd ,
                                 rmse_mw=float(np.sqrt(np.mean((F.y_pv.values[te] - p) ** 2)))))
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False); rows = []
            print("fit", rep, kind, sd, flush=True)
