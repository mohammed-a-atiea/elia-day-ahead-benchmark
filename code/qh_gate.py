import os
"""Quarter-hourly sensitivity at the gate-closure origin, single imbalance price.

The hourly schedules are held flat across the four quarters of each hour and settled against native
15-minute actuals, 15-minute day-ahead prices and 15-minute imbalance prices, with the single price
series. Compared with the same models settled hourly.
"""
import glob, json
import numpy as np, pandas as pd
from config import validated

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G
T0, T1 = pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2026-10-25 23:00", tz="UTC")
ld = pd.read_csv(f"{G}/data/quarter_hourly/load_q.csv", encoding="utf-8-sig", sep=";")
ld["datetime"] = pd.to_datetime(ld["datetime"], utc=True); ld = ld.groupby("datetime").totalload.sum()
w = pd.read_csv(f"{G}/data/quarter_hourly/wind_q.csv", encoding="utf-8-sig", sep=";")
w["datetime"] = pd.to_datetime(w["datetime"], utc=True)
on = w[w.offshoreonshore == "Onshore"].groupby("datetime").measured.sum()
off = w[w.offshoreonshore == "Offshore"].groupby("datetime").measured.sum().clip(lower=0.0)
wt = on.add(off, fill_value=0.0)
pv = pd.read_csv(f"{G}/data/quarter_hourly/pv_q.csv", encoding="utf-8-sig", sep=";")
pv["datetime"] = pd.to_datetime(pv["datetime"], utc=True); pv = pv.groupby("datetime").measured.sum()
q = pd.DataFrame({"load": ld, "wind": wt, "pv": pv}).sort_index()
q = q[(q.index >= T0) & (q.index <= T1 + pd.Timedelta(minutes=45))]
q = q.interpolate(limit_direction="both"); q["net"] = q.load - q.wind - q.pv
print("quarters %d, load %.1f%% wind %.1f%% pv %.1f%% observed" % (len(q), 100*q.load.notna().mean(), 100*q.wind.notna().mean(), 100*q.pv.notna().mean()))

def drive(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d["MTU (UTC)"].str.split(" - ").str[0], format="%d/%m/%Y %H:%M:%S", utc=True)
    return pd.Series(pd.to_numeric(d["Day-ahead Price (EUR/MWh)"], errors="coerce").values, index=t).sort_index()
daq = pd.concat([drive(f"{G}/data/drive_b.csv"), drive(f"{G}/data/drive_a.csv")]); daq = daq[~daq.index.duplicated()].sort_index()
pr = validated(pd.read_csv(f"{G}/data/extracts/imbprices.csv", parse_dates=["datetime"]))
imbq = pd.to_numeric(pr.set_index("datetime").imbalanceprice, errors="coerce").sort_index()
print("quarterly DA coverage in block %.1f%%, imbalance %.1f%%" % (
    100 * daq.reindex(q.index).notna().mean(), 100 * imbq.reindex(q.index).notna().mean()))

P = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv") for t in ["load", "wind", "pv"]}
b = P["load"][["ts"]].copy()
for t in ["load", "wind", "pv"]:
    for c in [c for c in P[t].columns if "|" in c]: b[c] = P[t][c].values
mt = sorted(glob.glob(f"{G}/results/mt_preds/raw_nwp_[0-9]*.npz"))
S = np.stack([np.load(f)["single"] for f in mt]); M = np.stack([np.load(f)["multi"] for f in mt])
for j, t in enumerate(["load", "wind", "pv"]):
    b[f"numpy_single|{t}"] = S[:, :, j].mean(0); b[f"numpy_multi|{t}"] = M[:, :, j].mean(0)
b["ts"] = pd.to_datetime(b.ts, utc=True); b = b.set_index("ts").sort_index()
MODELS = {"Persistence frozen": "any|Persistence_new", "Persistence lag24": "any|Persistence_old",
          "Ridge with weather": "short|Ridge_nwp", "Ridge no weather": "long|Ridge_nowx",
          "Single-task neural": "numpy_single", "Multi-task": "numpy_multi"}
rows = []
qh = q.index
for name, pre in MODELS.items():
    s = pd.Series((b[f"{pre}|load"] - b[f"{pre}|wind"] - b[f"{pre}|pv"]).values, index=b.index)
    sq = s.reindex(qh, method="ffill")
    act_q = q.net.reindex(qh)
    da_q, im_q = daq.reindex(qh), imbq.reindex(qh)
    m = act_q.notna() & da_q.notna() & im_q.notna() & sq.notna()
    dq = (act_q - sq)[m]
    cost_q = ((sq[m] * da_q[m]).sum() + (dq * im_q[m]).sum()) * 0.25 / 1e6
    # hourly reference on the same hours
    h = q.net.resample("h").mean().reindex(b.index)
    s_h = s.reindex(h.index); mh = h.notna() & s_h.notna()
    d_h = (h - s_h)[mh]
    da_h = daq.resample("h").mean().reindex(h.index); im_h = imbq.resample("h").mean().reindex(h.index)
    mh = mh & da_h.notna() & im_h.notna()
    cost_h = ((s_h[mh] * da_h[mh]).sum() + (d_h[mh] * im_h[mh]).sum()) / 1e6
    rmse_h = np.sqrt(np.mean(d_h[mh] ** 2)); rmse_q = np.sqrt(np.mean(dq ** 2))
    rows.append(dict(model=name, rmse_hourly=rmse_h, rmse_qh=rmse_q, cost_hourly=cost_h, cost_qh=cost_q,
                     diff=cost_q - cost_h, hours=int(mh.sum()), quarters=int(m.sum())))
R = pd.DataFrame(rows).sort_values("cost_hourly")
R["rank_h"] = R.cost_hourly.rank().astype(int); R["rank_q"] = R.cost_qh.rank().astype(int)
pd.set_option("display.width", 220)
print(R.round(1).to_string(index=False))
print("\nSpearman RMSE vs hourly cost %.3f, RMSE vs quarter-hourly cost %.3f" % (
    R.rmse_hourly.corr(R.cost_hourly, method="spearman"), R.rmse_qh.corr(R.cost_qh, method="spearman")))
print("ordering hourly:", list(R.sort_values("cost_hourly").model))
print("ordering quarter-hourly:", list(R.sort_values("cost_qh").model))
R.to_csv(f"{G}/results/qh_gate.csv", index=False)
# where does the difference come from: price-only and actual-only
rows2 = []
for name, pre in MODELS.items():
    s = pd.Series((b[f"{pre}|load"] - b[f"{pre}|wind"] - b[f"{pre}|pv"]).values, index=b.index)
    sq = s.reindex(qh, method="ffill"); act_q = q.net.reindex(qh)
    da_q, im_q = daq.reindex(qh), imbq.reindex(qh)
    m = act_q.notna() & da_q.notna() & im_q.notna() & sq.notna()
    dq = (act_q - sq)[m]
    flat = q.net.resample("h").mean().reindex(b.index).reindex(qh, method="ffill")
    df_ = (flat - sq)[m]
    q_cost = ((sq[m] * da_q[m]).sum() + (dq * im_q[m]).sum()) * 0.25 / 1e6
    p_only = ((sq[m] * da_q[m]).sum() + (df_ * im_q[m]).sum()) * 0.25 / 1e6
    rows2.append(dict(model=name, qh=q_cost, price_only=p_only, price_effect=p_only - q_cost,
                      actual_effect=q_cost - p_only))
print("\ndecomposition of the quarter-hourly move")
print(pd.DataFrame(rows2).round(1).to_string(index=False))
pd.DataFrame(rows2).to_csv(f"{G}/results/qh_gate_decomp.csv", index=False)
