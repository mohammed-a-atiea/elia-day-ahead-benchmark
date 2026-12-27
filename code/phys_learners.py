"""Section 5.2 physics table at the gate-closure origin, resumable.

Ridge and MLP trained on the representation targets (implied 100 m speed, clear-sky index) and
back-transformed to megawatts, scored against realised megawatts and against the representation's
own intermediate quantity. Same features, budget and selection rule as the raw-target baselines.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
OUT = f"{G}/results/phys_learners.csv"
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
def block(k):
    return [f"{k}_{s}" for s in ["L0", "L1", "L2", "L24", "L48", "L168",
                                 "r24mean", "r24std", "r24max", "r24min", "r168mean"]]
mask = lambda a, b: ((F.delivery_day >= a) & (F.delivery_day <= b)).values
VAL, TEST = ("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-10-25")
df = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True); tidx = pd.to_datetime(F.ts, utc=True)
capw = df["cap_wind_total_mw"].reindex(tidx).values
env = (df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0).reindex(tidx).values
def curve(v):
    v = np.asarray(v, float); o = np.zeros_like(v); a = (v >= 3) & (v < 12)
    o[a] = (v[a] ** 3 - 27) / 1701.0; o[(v >= 12) & (v < 25)] = 1.0; return o
def inv(p):
    p = np.clip(p, 0, 1); x = np.zeros_like(p); a = (p > 0) & (p < 1)
    x[a] = (p[a] * 1701 + 27) ** (1/3); x[p >= 1] = 12.0; return x
te0 = mask(*TEST)
SCHEMES = {"long": {"train": ("2020-10-09", "2024-09-30"), "rows": np.ones(len(F), bool)},
           "short": {"train": ("2024-03-15", "2024-09-30"), "rows": F.nwp_ok.values}}
done = set()
if os.path.exists(OUT):
    d = pd.read_csv(OUT); done = {(r.scheme, r.target, r.learner, int(r.seed)) for r in d.itertuples()}
rows = []
for sch, d in SCHEMES.items():
    tr = mask(*d["train"]) & d["rows"]; va = mask(*VAL) & d["rows"]; te = mask(*TEST) & d["rows"]
    for tgt, rep, tcol in [("wind", "windv", "windv_t"), ("pv", "kt", "kt_t")]:
        yrep = F[tcol].values; ymw = F[f"y_{tgt}"].values
        for wx, tag in [(False, "nowx"), (True, "nwp")]:
            if wx and sch == "long":
                continue
            X = F[CAL + block(rep) + (NWP if wx else [])].values
            for learner in ["ridge", "mlp"]:
                seeds = [42] if learner == "ridge" else [42, 7, 2026]
                for sd in seeds:
                    if (sch, tgt, learner, sd) in done:
                        continue
                    if learner == "ridge":
                        best = None
                        for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
                            r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(X[tr], yrep[tr])
                            e = np.sqrt(np.mean((yrep[va] - r.predict(X[va])) ** 2))
                            if best is None or e < best[0]:
                                best = (e, a, r)
                        p = best[2].predict(X[te]); alpha = best[1]
                    else:
                        m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                            alpha=1e-4, learning_rate_init=1e-3, max_iter=2000, early_stopping=True,
                            n_iter_no_change=15, validation_fraction=0.1, shuffle=False, random_state=sd))
                        m.fit(X[tr], yrep[tr]); p = m.predict(X[te]); alpha = np.nan
                    pmw = curve(np.clip(p, 0, 40)) * capw[te] if tgt == "wind" else np.clip(p, 0, 1.2) * env[te]
                    rows.append(dict(scheme=sch, wx=tag, target=tgt, learner=learner, seed=sd, alpha=alpha,
                                     rmse_mw=float(np.sqrt(np.mean((ymw[te] - pmw) ** 2))),
                                     rmse_rep=float(np.sqrt(np.mean((yrep[te] - p) ** 2)))))
                    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                    print("fit %-5s %-4s %-4s %-5s s%-4d rep %.4f mw %7.1f" % (sch, tgt, tag, learner, sd,
                          rows[-1]["rmse_rep"], rows[-1]["rmse_mw"]), flush=True)
                    rows = []
