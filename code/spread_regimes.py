import os
"""Settlement cost by day-ahead to imbalance spread regime.

The identity: total = sum A*P_DA + sum (A - S)*(P_IMB - P_DA). The first term is common to every
schedule, so a schedule's cost relative to perfect foresight is its error priced against the realised
spread. This script splits the test block into contiguous regimes by the sign of the block mean spread
and ranks the models inside each, then repeats over the whole available price record.
"""
import glob, json
import numpy as np, pandas as pd
from config import validated

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G
P = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv") for t in ["load", "wind", "pv"]}
b = P["load"][["ts", "y_net"]].copy()
for t in ["load", "wind", "pv"]:
    for c in [c for c in P[t].columns if "|" in c]: b[c] = P[t][c].values
mt = sorted(glob.glob(f"{G}/results/mt_preds/raw_nwp_[0-9]*.npz"))
S = np.stack([np.load(f)["single"] for f in mt]); M = np.stack([np.load(f)["multi"] for f in mt])
for j, t in enumerate(["load", "wind", "pv"]):
    b[f"numpy_single|{t}"] = S[:, :, j].mean(0); b[f"numpy_multi|{t}"] = M[:, :, j].mean(0)
b["ts"] = pd.to_datetime(b.ts, utc=True); b = b.set_index("ts").sort_index()

da = json.load(open(f"{G}/data/da_entsoe_be.json"))
das = pd.Series({pd.to_datetime(int(k), unit="ms", utc=True): (float(v) if v is not None else np.nan)
                 for k, v in da.items()}).sort_index().resample("h").mean()
def drive(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d["MTU (UTC)"].str.split(" - ").str[0], format="%d/%m/%Y %H:%M:%S", utc=True)
    return pd.Series(pd.to_numeric(d["Day-ahead Price (EUR/MWh)"], errors="coerce").values, index=t).resample("h").mean()
dr = pd.concat([drive(f"{G}/data/drive_b.csv"), drive(f"{G}/data/drive_a.csv")]); dr = dr[~dr.index.duplicated()]
dap_all = das.combine_first(dr).sort_index()
def imb(path):
    d = validated(pd.read_csv(path, parse_dates=["datetime"]))
    return pd.to_numeric(d.set_index("datetime").imbalanceprice, errors="coerce").resample("h").mean()
imb_all = pd.concat([imb(f"{G}/data/extracts/imbprices_val.csv"),
                     imb(f"{G}/data/extracts/imbprices.csv")])
imb_all = imb_all[~imb_all.index.duplicated()].sort_index()
spread_all = (imb_all - dap_all.reindex(imb_all.index)).dropna()
print("whole available price record: %s to %s, %d hours" % (spread_all.index.min().date(),
      spread_all.index.max().date(), len(spread_all)))
print("  mean DA %.2f  mean imbalance %.2f  mean spread %+.2f  sd %.2f  imbalance above DA in %.1f%% of hours" % (
    dap_all.reindex(spread_all.index).mean(), imb_all.reindex(spread_all.index).mean(),
    spread_all.mean(), spread_all.std(), 100 * (spread_all > 0).mean()))
print("  by quarter:", {str(k): round(float(v), 1) for k, v in spread_all.groupby(spread_all.index.to_period("Q")).mean().items()})

MODELS = {"Persistence frozen": "any|Persistence_new", "Persistence lag24": "any|Persistence_old",
          "Ridge with weather": "short|Ridge_nwp", "Ridge no weather": "long|Ridge_nowx",
          "Single-task neural": "numpy_single", "Multi-task": "numpy_multi"}
te = b.index
spread = spread_all.reindex(te)
dap = dap_all.reindex(te)
print("\ntest-block mean spread %+.2f EUR/MWh over %d hours" % (spread.mean(), spread.notna().sum()))

monthly = spread.groupby(spread.index.to_period("M")).mean()
pos = monthly[monthly > 0].index; neg = monthly[monthly <= 0].index
print("months with positive mean spread: %d, negative: %d" % (len(pos), len(neg)))
grp = pd.Series(index=spread.index, dtype=object)
grp[spread.index.to_period("M").isin(pos)] = "positive-spread months"
grp[spread.index.to_period("M").isin(neg)] = "negative-spread months"

rows = []
for g in ["negative-spread months", "positive-spread months"]:
    idx = grp[grp == g].index
    sp = spread.reindex(idx)
    act = b.y_net.reindex(idx).values
    base = (act * dap.reindex(idx).values).sum() / 1e6
    for name, pre in MODELS.items():
        s = (b[f"{pre}|load"] - b[f"{pre}|wind"] - b[f"{pre}|pv"]).reindex(idx).values
        d = act - s
        tot = base + (d * sp.values).sum() / 1e6
        rows.append(dict(regime=g, hours=len(idx), mean_spread=sp.mean(), model=name,
                         rmse=float(np.sqrt(np.mean(d ** 2))), tot_meur=tot,
                         spread_cost=(d * sp.values).sum() / 1e6))
R = pd.DataFrame(rows)
for g, d in R.groupby("regime"):
    d = d.copy(); d["rank"] = d.tot_meur.rank().astype(int)
    print("\n=== %s (%d hours, mean spread %+.2f EUR/MWh) ===" % (g, d.hours.iloc[0], d.mean_spread.iloc[0]))
    print(d.sort_values("tot_meur")[["model", "rmse", "spread_cost", "tot_meur", "rank"]].round(1).to_string(index=False))
    print("  Spearman RMSE vs cost: %.3f" % d.rmse.corr(d.tot_meur, method="spearman"))
R.to_csv(f"{G}/results/settlement_regimes.csv", index=False)
