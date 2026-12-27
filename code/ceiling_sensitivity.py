import os
"""Reviewer item 14 restored at the gate-closure origin: how much does the photovoltaic result depend
on how the clear-sky envelope is built?

Three ceiling variants, all available in the aligned dataset: the published best-of-orientations
maximum at 35 degrees, a single fixed plane, and the horizontal clear-sky global irradiance (tilt
zero). For each, the clear-sky index is redefined against that ceiling, the same learner is retrained
on it, and the result is mapped back through the same ceiling before scoring in MW.
"""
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
mask = lambda a, b: ((F.delivery_day >= a) & (F.delivery_day <= b)).values
df = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True); ts = pd.to_datetime(F.ts, utc=True)
cap = df["cap_pv_mw"].reindex(ts).values
CEIL = {"best of 35 deg orientations (published)": "poa_clear_max_hourly_wm2",
        "single fixed plane": "poa_clear_hourly_wm2",
        "horizontal, tilt zero": "ghi_clear_hourly_wm2"}
VAL, TEST = ("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-10-25")
tr = mask("2024-03-15", "2024-09-30") & F.nwp_ok.values
va = mask(*VAL) & F.nwp_ok.values; te = mask(*TEST) & F.nwp_ok.values
X = F[CAL + blk("kt") + NWP].values
y = F.y_pv.values
rows = []
for lab, col in CEIL.items():
    ceil = df[col].reindex(ts).values
    env = cap * ceil / 1000.0
    day = env >= 1.0
    kt = np.zeros_like(env)
    kt[day] = np.clip(y[day] / env[day], 0.0, 1.2)
    best = None
    for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(X[tr], kt[tr])
        e = np.sqrt(np.mean((kt[va] - r.predict(X[va])) ** 2))
        if best is None or e < best[0]: best = (e, a, r)
    p = best[2].predict(X[te])
    pmw = np.clip(p, 0, 1.2) * env[te]
    rows.append(dict(ceiling=lab, alpha=best[1],
                     kt_rmse=float(np.sqrt(np.mean((kt[te] - p) ** 2))),
                     pv_rmse_mw=float(np.sqrt(np.mean((y[te] - pmw) ** 2))),
                     kt_mean=float(kt[te].mean()), env_max=float(env[te].max())))
R = pd.DataFrame(rows)
print(R.round(3).to_string(index=False))
R.to_csv(f"{G}/results/ceiling_sensitivity.csv", index=False)
