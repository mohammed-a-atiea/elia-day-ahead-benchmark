"""Baseline MLPs with the configuration the paper documents: inputs and targets
standardised on the training block, three seeds, seed-mean error.

Same architecture and split as baselines_clean.py; the only change is target
standardisation, which is what Section 4.6 states and what phys_table.py does.
Usage: python3 mlp_baselines_std.py <target>
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
TGT = sys.argv[1]
OUT = f"{G}/results/mlp_std_{TGT}.csv"
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
def block(k):
    return [f"{k}_{s}" for s in ["L0", "L1", "L2", "L24", "L48", "L168",
                                 "r24mean", "r24std", "r24max", "r24min", "r168mean"]]
def mask(a, b):
    return ((F.delivery_day >= a) & (F.delivery_day <= b)).values
VAL, TEST = ("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-10-25")
SCH = {"long_nowx": (("2020-10-09", "2024-09-30"), np.ones(len(F), bool), False),
       "short_nowx": (("2024-03-15", "2024-09-30"), F.nwp_ok.values, False),
       "short_nwp": (("2024-03-15", "2024-09-30"), F.nwp_ok.values, True)}
y = F[f"y_{TGT}"].values
rows = []
if os.path.exists(OUT):
    rows = pd.read_csv(OUT).to_dict("records")
have = {(r["scheme"], int(r["seed"])) for r in rows}
for sch, (train, rws, wx) in SCH.items():
    tr = mask(*train) & rws; va = mask(*VAL) & rws; te = mask(*TEST) & rws
    X = F[CAL + block(TGT) + (NWP if wx else [])].values
    for sd in [0, 1, 2]:
        if (sch, sd) in have:
            continue
        mu, sg = y[tr].mean(), y[tr].std()
        m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
            alpha=1e-4, learning_rate_init=1e-3, max_iter=2000, early_stopping=True,
            n_iter_no_change=15, validation_fraction=0.1, shuffle=False, random_state=sd))
        m.fit(X[tr], (y[tr] - mu) / sg)
        p = m.predict(X[te]) * sg + mu
        rows.append(dict(scheme=sch, seed=sd, n_iter=int(m.named_steps["mlpregressor"].n_iter_),
                         RMSE=mean_squared_error(y[te], p) ** 0.5, MAE=mean_absolute_error(y[te], p),
                         R2=r2_score(y[te], p), bias=float(np.mean(p - y[te]))))
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(sch, sd, round(rows[-1]["RMSE"], 1), flush=True)
D = pd.DataFrame(rows)
print(D.groupby("scheme")[["RMSE", "MAE", "R2", "bias"]].mean().round(2).to_string())
