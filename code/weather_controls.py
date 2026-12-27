import os
"""Weather-input controls at the gate-closure origin: lagged observed weather and
observed weather at the target hour, on the short window, same split as baselines_clean."""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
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
tr = mask("2024-03-15", "2024-09-30") & F.nwp_ok.values
va = mask("2024-10-01", "2025-09-30") & F.nwp_ok.values
te = mask("2025-10-01", "2026-10-25") & F.nwp_ok.values

WXSETS = {"nwp": NWP, "lag": ["windv_L24", "kt_L24"], "tgt": ["windv_t", "kt_t"]}
rows = []
for tgt in ["wind", "pv"]:
    y = F[f"y_{tgt}"].values
    for wx, cols in WXSETS.items():
        X = F[CAL + block(tgt) + cols].values
        best = None
        for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(X[tr], y[tr])
            e = mean_squared_error(y[va], r.predict(X[va])) ** 0.5
            if best is None or e < best[0]:
                best = (e, a, r)
        p = best[2].predict(X[te])
        rows.append(dict(target=tgt, weather=wx, alpha=best[1], RMSE=mean_squared_error(y[te], p) ** 0.5,
                         R2=r2_score(y[te], p), bias=float(np.mean(p - y[te]))))
D = pd.DataFrame(rows)
print(D.round(1).to_string(index=False))
D.to_csv(f"{G}/results/weather_controls.csv", index=False)
