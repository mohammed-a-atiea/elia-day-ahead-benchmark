"""Section 5.2 table: raw megawatt targets against the physics representation, three learners,
targets standardised on the training block in every arm, same features, budget and splits. Resumable."""
import os
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G; OUT = f"{G}/results/phys_table.csv"
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
blk = lambda k: [f"{k}_{s}" for s in ["L0","L1","L2","L24","L48","L168","r24mean","r24std","r24max","r24min","r168mean"]]
mask = lambda a, b: ((F.delivery_day >= a) & (F.delivery_day <= b)).values
VAL, TEST = ("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-10-25")
df = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True); tidx = pd.to_datetime(F.ts, utc=True)
capw = df["cap_wind_total_mw"].reindex(tidx).values
env = (df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0).reindex(tidx).values
def curve(v):
    v = np.asarray(v, float); o = np.zeros_like(v); a = (v >= 3) & (v < 12)
    o[a] = (v[a] ** 3 - 27) / 1701.0; o[(v >= 12) & (v < 25)] = 1.0; return o
SCHEMES = {"long_nowx": dict(train=("2020-10-09", "2024-09-30"), rows=np.ones(len(F), bool), wx=False),
           "short_nwp": dict(train=("2024-03-15", "2024-09-30"), rows=F.nwp_ok.values, wx=True)}
done = set()
if os.path.exists(OUT):
    d = pd.read_csv(OUT); done = {(r.scheme, r.target, r.rep, r.learner, int(r.seed)) for r in d.itertuples()}
rows = []
for sch, d in SCHEMES.items():
    tr = mask(*d["train"]) & d["rows"]; va = mask(*VAL) & d["rows"]; te = mask(*TEST) & d["rows"]
    for tgt, (raw_k, ph_k, ycol) in {"pv": ("pv", "kt", "y_pv"), "wind": ("wind", "windv", "y_wind")}.items():
        ymw = F[ycol].values
        for rep, k, tcol in [("raw", raw_k, ycol), ("phys", ph_k, "kt_t" if tgt == "pv" else "windv_t")]:
            X = F[CAL + blk(k) + (NWP if d["wx"] else [])].values
            y = F[tcol].values
            for learner in ["ridge", "mlp"]:
                for sd in ([0] if learner == "ridge" else [0, 1, 2]):
                    if (sch, tgt, rep, learner, sd) in done: continue
                    mu, sg = y[tr].mean(), y[tr].std(); yz = (y - mu) / sg
                    if learner == "ridge":
                        best = None
                        for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
                            r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(X[tr], yz[tr])
                            e = np.mean((yz[va] - r.predict(X[va])) ** 2)
                            if best is None or e < best[0]: best = (e, a, r)
                        p = best[2].predict(X[te]) * sg + mu
                    else:
                        m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                            alpha=1e-4, learning_rate_init=1e-3, max_iter=2000, early_stopping=True,
                            n_iter_no_change=15, validation_fraction=0.1, shuffle=False, random_state=sd))
                        m.fit(X[tr], yz[tr]); p = m.predict(X[te]) * sg + mu
                    if rep == "phys":
                        pmw = np.clip(p, 0, 1.2) * env[te] if tgt == "pv" else curve(np.clip(p, 0, 40)) * capw[te]
                        rmse_rep = float(np.sqrt(np.mean((y[te] - p) ** 2)))
                    else:
                        pmw = p; rmse_rep = np.nan
                    rows.append(dict(scheme=sch, target=tgt, rep=rep, learner=learner, seed=sd,
                                     rmse_mw=float(np.sqrt(np.mean((ymw[te] - pmw) ** 2))), rmse_rep=rmse_rep))
                    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False); rows = []
                    print("fit", sch, tgt, rep, learner, sd, flush=True)
