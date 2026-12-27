"""Dispatch/cost experiment: settle each model's net-load schedule against
Elia's realised quarter-hour imbalance prices, on the identical test window."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, CODE, result, figure)
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

H = 24
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))
SPLITS = {"train": ("2024-02-01", "2024-09-30 23:59:59"),
          "val": ("2024-10-01", "2025-09-30 23:59:59"),
          "test": ("2025-10-01", "2026-10-25 23:59:59")}

h = json.load(open(NWP))["hourly"]
W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                 index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
W = W.drop(columns=[c for c in W.columns if W[c].isna().all()])
for c in W.columns:
    W[c] = W[c].interpolate(limit_direction="both")
rad = np.deg2rad(W["wind_direction_100m_previous_day1"])
W["u100"] = -W["wind_speed_100m_previous_day1"] * np.sin(rad)
W["v100"] = -W["wind_speed_100m_previous_day1"] * np.cos(rad)
W["shear"] = W["wind_speed_100m_previous_day1"] - W["wind_speed_10m_previous_day1"]
WB = W[[c for c in W.columns if c.endswith("previous_day1")] + ["u100", "v100", "shear"]].add_prefix("nwp_")


def build(y, wx):
    d = pd.DataFrame({"y": y, "hour": df["hour_local"], "dow": df["dow_local"], "doy": df["doy"]},
                     index=df.index)
    s = d["y"].shift(H)
    f = pd.DataFrame(index=d.index)
    f["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24); f["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    f["dow_sin"] = np.sin(2 * np.pi * d["dow"] / 7); f["dow_cos"] = np.cos(2 * np.pi * d["dow"] / 7)
    f["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25); f["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    for lag in [24, 25, 26, 48, 72, 168]:
        f[f"lag{lag}"] = d["y"].shift(lag)
    f["roll24_mean"] = s.rolling(24).mean(); f["roll24_std"] = s.rolling(24).std()
    f["roll24_max"] = s.rolling(24).max(); f["roll24_min"] = s.rolling(24).min()
    f["roll168_mean"] = s.rolling(168).mean()
    if wx:
        f = f.join(WB)
    f["target"] = d["y"]
    return f


def parts(f):
    return {k: f[(f.index >= pd.Timestamp(a, tz="UTC")) & (f.index <= pd.Timestamp(b, tz="UTC"))]
            for k, (a, b) in SPLITS.items()}


PRED = {}
PRED_VAL = {}
for col in ["load_mw", "wind_mw", "pv_mw"]:
    y = df[col].astype(float)
    for wx, tag in [(False, "nowx"), (True, "nwp")]:
        f = build(y, wx).dropna()
        f = f[~f.index.isin(imputed)]
        P = parts(f)
        feats = [c for c in f.columns if c != "target"]
        Xtr, ytr = P["train"][feats].values, P["train"]["target"].values
        Xva, yva = P["val"][feats].values, P["val"]["target"].values
        Xte, yte = P["test"][feats].values, P["test"]["target"].values
        idx = P["test"].index
        PRED[("Persistence", col)] = pd.Series(P["test"]["lag24"].values, index=idx)
        PRED_VAL[("Persistence", col)] = pd.Series(P["val"]["lag24"].values, index=P["val"].index)
        best = None
        for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(Xtr, ytr)
            e = mean_squared_error(yva, r.predict(Xva)) ** 0.5
            if best is None or e < best[0]:
                best = (e, a, r)
        PRED[(f"Ridge_{tag}", col)] = pd.Series(best[2].predict(Xte), index=idx)
        PRED_VAL[(f"Ridge_{tag}", col)] = pd.Series(best[2].predict(Xva), index=P["val"].index)
        if wx:
            m = make_pipeline(StandardScaler(),
                              MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-4,
                                           learning_rate_init=1e-3, max_iter=250,
                                           early_stopping=True, n_iter_no_change=12,
                                           validation_fraction=0.1, shuffle=False, random_state=42))
            m.fit(Xtr, ytr)
            PRED[("MLP_nwp", col)] = pd.Series(m.predict(Xte), index=idx)
            PRED_VAL[("MLP_nwp", col)] = pd.Series(m.predict(Xva), index=P["val"].index)

# ---- multi-task (numpy shared trunk, union inputs, NWP) ----------------------
src = open(os.path.join(CODE, "multitask_np.py")).read()
exec(src.split(chr(10) + "rows = []" + chr(10))[0])
SPLITS.clear(); SPLITS.update({"train": ("2024-02-01", "2024-09-30 23:59:59"),
                               "val": ("2024-10-01", "2025-09-30 23:59:59"),
                               "test": ("2025-10-01", "2026-10-25 23:59:59")})
smap = {"load_mw": df["load_mw"].astype(float), "wind_mw": df["wind_mw"].astype(float),
        "pv_mw": df["pv_mw"].astype(float)}
f = union_features(smap).join(WB).dropna()
f = f[~f.index.isin(imputed)]
y = pd.DataFrame({k: smap[k].reindex(f.index).values for k in smap}, index=f.index)
sm = split_mask(f.index)
xs = StandardScaler().fit(f[sm["train"]].values)
Xtr, Xva, Xte = (xs.transform(f[sm["train"]].values), xs.transform(f[sm["val"]].values),
                 xs.transform(f[sm["test"]].values))
ys = StandardScaler().fit(y[sm["train"]].values)
net = train_mlp(Xtr, ys.transform(y[sm["train"]].values), Xva, ys.transform(y[sm["val"]].values))
Pmt = ys.inverse_transform(net(Xte))
idx = f.index[sm["test"]]
for j, k in enumerate(smap):
    PRED[("MultiTask_nwp", k)] = pd.Series(Pmt[:, j], index=idx)
Pval = ys.inverse_transform(net(Xva))
for j, k in enumerate(smap):
    PRED_VAL[("MultiTask_nwp", k)] = pd.Series(Pval[:, j], index=f.index[sm["val"]])

MODELS = ["Persistence", "Ridge_nowx", "Ridge_nwp", "MLP_nwp", "MultiTask_nwp"]
common = None
for m in MODELS:
    i = PRED[(m, "load_mw")].index
    common = i if common is None else common.intersection(i)
print("common test hours:", len(common))

# ---- prices ------------------------------------------------------------------
pr = pd.read_csv(IMB, parse_dates=["datetime"])
pr = pr.set_index("datetime").sort_index()
for c in ["marginalincrementalprice", "marginaldecrementalprice", "imbalanceprice"]:
    pr[c] = pd.to_numeric(pr[c], errors="coerce")
hourly = pr[["marginalincrementalprice", "marginaldecrementalprice", "imbalanceprice"]].resample("h").mean()
hourly = hourly.reindex(common)
print("price coverage on test hours:", int(hourly["imbalanceprice"].notna().sum()), "of", len(common))
print("mean inc %.1f dec %.1f eur/MWh" % (hourly.marginalincrementalprice.mean(),
                                          hourly.marginaldecrementalprice.mean()))

act = pd.DataFrame({k: smap[k].reindex(common) for k in smap})
net_act = act.load_mw - act.wind_mw - act.pv_mw
rows = []
for m in MODELS:
    fc = pd.DataFrame({k: PRED[(m, k)].reindex(common) for k in smap})
    net_fc = fc.load_mw - fc.wind_mw - fc.pv_mw
    delta = net_act - net_fc                      # >0 : we scheduled too little
    inc = hourly.marginalincrementalprice.values
    dec = hourly.marginaldecrementalprice.values
    cost = np.where(delta > 0, delta * inc, delta * dec)          # EUR per hour
    rows.append({"model": m, "net_RMSE_MW": mean_squared_error(net_act, net_fc) ** 0.5,
                 "net_MAE_MW": float((net_act - net_fc).abs().mean()),
                 "bias_MW": float((net_fc - net_act).mean()),
                 "cost_MEUR": float(np.nansum(cost) / 1e6),
                 "abs_imbalance_GWh": float(delta.abs().sum() / 1e3),
                 "cost_per_MWh_error": float(np.nansum(cost) / (delta.abs().sum())),
                 "short_GWh": float(delta[delta > 0].sum() / 1e3),
                 "long_GWh": float(-delta[delta < 0].sum() / 1e3),
                 "cost_short_MEUR": float(np.nansum(np.where(delta > 0, delta * inc, 0)) / 1e6),
                 "cost_long_MEUR": float(np.nansum(np.where(delta < 0, delta * dec, 0)) / 1e6)})
res = pd.DataFrame(rows).sort_values("cost_MEUR")
res["rank_cost"] = res.cost_MEUR.rank().astype(int)
res["rank_rmse"] = res.net_RMSE_MW.rank().astype(int)
print("\n=== dispatch cost on realised Elia imbalance prices ===")
print(res.round(2).to_string(index=False))

# ---- mechanism 1: asymmetry ---------------------------------------------------
print("\n=== asymmetry: price paid per MWh when short vs received when long ===")
asym = []
for m in MODELS:
    fc = pd.DataFrame({k: PRED[(m, k)].reindex(common) for k in smap})
    delta = net_act - (fc.load_mw - fc.wind_mw - fc.pv_mw)
    short = delta > 0
    asym.append({"model": m,
                 "mean_price_short": float(hourly.marginalincrementalprice[short].mean()),
                 "mean_price_long": float(hourly.marginaldecrementalprice[~short].mean()),
                 "hours_short": int(short.sum()), "hours_long": int((~short).sum()),
                 "EUR_per_MWh_short": float(np.nansum(delta[short] * hourly.marginalincrementalprice[short]) / delta[short].sum()),
                 "EUR_per_MWh_long": float(np.nansum(delta[~short] * hourly.marginaldecrementalprice[~short]) / delta[~short].sum())})
asym = pd.DataFrame(asym)
print(asym.round(2).to_string(index=False))

# ---- mechanism 2: timing ------------------------------------------------------
ramp = net_act.diff().abs()
thr = ramp.quantile(0.80)
print(f"\n=== timing: ramp hours = |net-load ramp| >= {thr:.0f} MW/h (top 20%) ===")
tim = []
for m in MODELS:
    fc = pd.DataFrame({k: PRED[(m, k)].reindex(common) for k in smap})
    delta = net_act - (fc.load_mw - fc.wind_mw - fc.pv_mw)
    cost = np.where(delta > 0, delta * hourly.marginalincrementalprice, delta * hourly.marginaldecrementalprice)
    c = pd.Series(cost, index=common)
    r = (ramp >= thr)
    tim.append({"model": m,
                "abs_err_ramp_MW": float(delta[r].abs().mean()),
                "abs_err_calm_MW": float(delta[~r].abs().mean()),
                "cost_ramp_MEUR": float(c[r].sum() / 1e6),
                "cost_calm_MEUR": float(c[~r].sum() / 1e6),
                "EUR_per_MWh_ramp": float(c[r].sum() / delta[r].abs().sum()),
                "EUR_per_MWh_calm": float(c[~r].sum() / delta[~r].abs().sum()),
                "ramp_share_of_cost_pct": float(100 * c[r].sum() / c.sum())})
tim = pd.DataFrame(tim)
print(tim.round(2).to_string(index=False))
res.to_csv(os.path.join(RESULTS, "dispatch_cost.csv"), index=False)
asym.to_csv(os.path.join(RESULTS, "dispatch_asymmetry.csv"), index=False)
tim.to_csv(os.path.join(RESULTS, "dispatch_timing.csv"), index=False)
