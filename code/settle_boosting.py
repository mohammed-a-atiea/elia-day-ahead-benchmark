import os
"""Settlement of the boosted-tree schedule, kept outside the pre-declared set.

Same gate-closure origin, splits and settlement arithmetic as settlement_full.py:
DA = sum S * P_DA, IMB = sum (A - S) * P_IMB, total = DA + IMB. The trees are fitted on the
short window with day-1 NWP, the information set of the weather-driven rows they sit beside.
Histogram boosting splits on feature ranks, so the target is standardised and the inputs are not.
"""
import json, numpy as np, pandas as pd
from config import validated
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
P = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv", parse_dates=["ts"]) for t in ["load", "wind", "pv"]}
b = P["load"][["ts", "y_net"]].copy()
for t in ["load", "wind", "pv"]:
    for c in [c for c in P[t].columns if "|" in c]:
        b[c] = P[t][c].values
b["ts"] = pd.to_datetime(b.ts, utc=True); b = b.set_index("ts").sort_index()

CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
def block(k):
    return [f"{k}_{s}" for s in ["L0", "L1", "L2", "L24", "L48", "L168",
                                 "r24mean", "r24std", "r24max", "r24min", "r168mean"]]
def mask(a, c):
    return ((F.delivery_day >= a) & (F.delivery_day <= c)).values
tr = mask("2024-03-15", "2024-09-30") & F.nwp_ok.values
te = mask("2025-10-01", "2026-10-25") & F.nwp_ok.values
pred = {}
for tgt in ["load", "wind", "pv"]:
    y = F[f"y_{tgt}"].values
    X = F[CAL + block(tgt) + NWP].values
    mu, sg = y[tr].mean(), y[tr].std()
    g = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                      early_stopping=True, validation_fraction=0.1, random_state=42)
    g.fit(X[tr], (y[tr] - mu) / sg)
    pred[tgt] = g.predict(X[te]) * sg + mu
S = pred["load"] - pred["wind"] - pred["pv"]
bt = b.loc[pd.DatetimeIndex(F.ts[te]).tz_convert("UTC")]
assert len(bt) == len(S), (len(bt), len(S))

da = json.load(open(f"{G}/data/da_entsoe_be.json"))
das = pd.Series({pd.to_datetime(int(k), unit="ms", utc=True): (float(v) if v is not None else np.nan)
                 for k, v in da.items()}).sort_index().resample("h").mean()
def drive(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d["MTU (UTC)"].str.split(" - ").str[0], format="%d/%m/%Y %H:%M:%S", utc=True)
    return pd.Series(pd.to_numeric(d["Day-ahead Price (EUR/MWh)"], errors="coerce").values, index=t).resample("h").mean()
dr = pd.concat([drive(f"{G}/data/drive_b.csv"), drive(f"{G}/data/drive_a.csv")]).sort_index()
dr = dr[~dr.index.duplicated()]
dap = das.combine_first(dr).reindex(bt.index)
pr = validated(pd.read_csv(f"{G}/data/extracts/imbprices.csv", parse_dates=["datetime"]))
pr["imbalanceprice"] = pd.to_numeric(pr["imbalanceprice"], errors="coerce")
imb = pr.set_index("datetime")["imbalanceprice"].resample("h").mean().reindex(bt.index)
ok = dap.notna() & imb.notna()
act = bt.y_net.values[ok]; s = S[ok]
delta = act - s
da_term = (s * dap.values[ok]).sum() / 1e6
imb_s = (delta * imb.values[ok]).sum() / 1e6
print("hours %d  RMSE %.1f  bias %+.1f  DA %.1f  IMB %.1f  TOT %.1f" % (
    ok.sum(), np.sqrt(np.mean(delta ** 2)), np.mean(s - act), da_term, imb_s, da_term + imb_s))
pd.DataFrame([dict(model="Gradient boosting, with weather", net_rmse=float(np.sqrt(np.mean(delta ** 2))),
                   bias=float(np.mean(s - act)), DA=float(da_term), IMB=float(imb_s),
                   TOT=float(da_term + imb_s))]).to_csv(f"{G}/results/settlement_boosting.csv", index=False)
