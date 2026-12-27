"""Gradient-boosting component of Table 7.

Table 7 reports the boosting arm in its third column only: the short training window with the
day-1 forecast block, the same rows, the same split and the same feature blocks as
mlp_baselines_std.py. This script trains that arm and writes results/boosting_components.csv
with one row per target (rmse, r2), which is what tables_v8_std.py reads.

The arm is excluded from the benchmark by pre-declaration, which is why it appears as a single
row with no seed spread. The configuration below is the one Section 4.5 states and the one
settle_boosting.py costs, so the row of Table 7 and the row of Table 9 are the same arm.
Usage: python3 code/boosting_components.py
"""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = ROOT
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


TRAIN, TEST = ("2024-03-15", "2024-09-30"), ("2025-10-01", "2026-10-25")
tr = mask(*TRAIN) & F.nwp_ok.values
te = mask(*TEST) & F.nwp_ok.values
rows = []
preds, truth = {}, {}
for tgt in ["load", "wind", "pv"]:
    X = F[CAL + block(tgt) + NWP].values
    y = F[f"y_{tgt}"].values
    mu, sg = y[tr].mean(), y[tr].std()
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                      early_stopping=True, validation_fraction=0.1, random_state=42)
    m.fit(X[tr], (y[tr] - mu) / sg)
    p = m.predict(X[te]) * sg + mu
    preds[tgt], truth[tgt] = p, y[te]
    rows.append(dict(target=tgt, rmse=float(mean_squared_error(y[te], p) ** 0.5),
                     r2=float(r2_score(y[te], p))))
    print("%-5s rmse %.1f  r2 %.3f  n_train %d  n_test %d" % (tgt, rows[-1]["rmse"], rows[-1]["r2"],
                                                              int(tr.sum()), int(te.sum())))
pd.DataFrame(rows).to_csv(f"{G}/results/boosting_components.csv", index=False)
print("wrote results/boosting_components.csv")

# Net-load decomposition of the same arm: the note under Table 7 reports why the three component
# errors do not add to the net-load error of Table 9, and those numbers come from here.
e = {t: truth[t] - preds[t] for t in preds}
p_net = preds["load"] - preds["wind"] - preds["pv"]
y_net = truth["load"] - truth["wind"] - truth["pv"]
e_net = y_net - p_net
cov = lambda a, b: float(np.mean(e[a] * e[b]))
dec = dict(net_rmse=float(np.sqrt(np.mean(e_net ** 2))), bias_net=float(e_net.mean()),
           rmse_load=float(np.sqrt(np.mean(e["load"] ** 2))),
           rmse_wind=float(np.sqrt(np.mean(e["wind"] ** 2))),
           rmse_pv=float(np.sqrt(np.mean(e["pv"] ** 2))),
           sum_of_squares=float(np.mean(e["load"] ** 2) + np.mean(e["wind"] ** 2) + np.mean(e["pv"] ** 2)),
           cov_load_wind=cov("load", "wind"), cov_load_pv=cov("load", "pv"), cov_wind_pv=cov("wind", "pv"),
           corr_load_wind=float(np.corrcoef(e["load"], e["wind"])[0, 1]),
           corr_load_pv=float(np.corrcoef(e["load"], e["pv"])[0, 1]),
           corr_wind_pv=float(np.corrcoef(e["wind"], e["pv"])[0, 1]),
           n_test=int(te.sum()))
pd.DataFrame([dec]).to_csv(f"{G}/results/boosting_net_decomp.csv", index=False)
print("net-load decomposition:", {k: round(v, 4) if isinstance(v, float) else v for k, v in dec.items()})
print("wrote results/boosting_net_decomp.csv")
