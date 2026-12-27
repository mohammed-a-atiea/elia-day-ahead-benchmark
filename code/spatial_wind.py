import os
"""Spatial wind sensitivity at the gate-closure origin.

Three input variants for the wind models, everything else identical (features, splits, budget,
selection rule):
  centroid  - the single point used in the main runs (already in features.csv.gz)
  fivepoint - the centroid plus the four extra points as separate features
  weighted  - a capacity-weighted spatial mean of the five points, plus the spatial spread
"""
import json, glob, sys
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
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
mask = lambda a, b: ((F.delivery_day >= a) & (F.delivery_day <= b)).mask if False else ((F.delivery_day >= a) & (F.delivery_day <= b)).values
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
print("aligned four extra points; non-null fractions:", [round(float(F[p].notna().mean()), 3) for p in pts])
cap = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
cap.index = pd.to_datetime(cap.index, utc=True)
ts = pd.to_datetime(F.ts, utc=True)
off = cap["cap_wind_off_mw"].reindex(ts).values; on = cap["cap_wind_on_mw"].reindex(ts).values
w_off = off / (off + on); w_on = 1 - w_off
F["ws_weighted"] = (w_off * 0.5 * (F[pts[0]] + F[pts[1]]) + w_on * 0.5 * (F[pts[2]] + F[pts[3]]))
allp = F[["wind_speed_100m"] + pts]
F["ws_spread"] = allp.max(axis=1) - allp.min(axis=1)
print("weighted mean vs centroid: corr %.3f, mean %.2f vs %.2f m/s, spread mean %.2f" % (
    F.ws_weighted.corr(F.wind_speed_100m), F.ws_weighted.mean(), F.wind_speed_100m.mean(), F.ws_spread.mean()))
DESIGN = sys.argv[1] if len(sys.argv) > 1 else "union"
# "clean" drops the hours whose extra-point value comes from a run two days before delivery
# instead of one, i.e. the delivery hours whose UTC date is not the local delivery day.
CLEAN = len(sys.argv) > 2 and sys.argv[2] == "clean"
BLOCKS = CAL + (blk("load") + blk("wind") + blk("pv") if DESIGN == "union" else blk("wind"))
VAR = {"centroid": NWP, "fivepoint": NWP + pts,
       "weighted": [c for c in NWP if c != "wind_speed_100m"] + ["ws_weighted", "ws_spread"]}
VAL, TEST = ("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-10-25")
cov = F[pts].notna().all(axis=1).values & F.wind_speed_100m.notna().values
print("hours covered by all five points: %d (short window only, the extra points start 2024-03-14)" % cov.sum())
tr = mask("2024-03-15", "2024-09-30") & F.nwp_ok.values & cov
va = mask(*VAL) & F.nwp_ok.values & cov; te = mask(*TEST) & F.nwp_ok.values & cov
_mis = (pd.to_datetime(F.ts, utc=True).dt.strftime("%Y-%m-%d").values != F.delivery_day.astype(str).values)
if CLEAN:
    te = te & ~_mis
    print("clean mode: %d test hours dropped, %d kept" % (int((mask(*TEST) & F.nwp_ok.values & cov & _mis).sum()), int(te.sum())))
y = F.y_wind.values
rows = []
PRED = {"ytrue": y[te]}
for name, cols in VAR.items():
    X = F[BLOCKS + cols].values
    best = None
    for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(X[tr], y[tr])
        e = np.sqrt(np.mean((y[va] - r.predict(X[va])) ** 2))
        if best is None or e < best[0]: best = (e, a, r)
    p = best[2].predict(X[te])
    PRED[name] = p
    rows.append(dict(variant=name, alpha=best[1], rmse=float(np.sqrt(np.mean((y[te] - p) ** 2))),
                     n_feat=len(BLOCKS + cols)))
R = pd.DataFrame(rows)
R["delta_vs_centroid"] = R.rmse - R.loc[R.variant == "centroid", "rmse"].iloc[0]
print(R.round(1).to_string(index=False))
R.to_csv(f"{G}/results/spatial_wind_ridge_" + DESIGN + ("_clean" if CLEAN else "") + ".csv", index=False)
np.savez(f"{G}/results/spatial_preds_ridge_" + DESIGN + ("_clean" if CLEAN else "") + ".npz", **PRED)
