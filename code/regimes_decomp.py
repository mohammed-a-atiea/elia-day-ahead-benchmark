"""Settlement decomposition inside each spread regime: the numbers quoted in Section 6.

The regimes are the ones spread_regimes.py defines, contiguous months whose mean day-ahead to
imbalance spread is positive or negative. Inside each regime, for every schedule, the settlement
term is split into a systematic part, the mean bias priced at the regime's mean spread, and a
covariance part, the remainder:

    total      = sum over hours of (A - S) * spread, in MEUR
    systematic = mean(A - S) * mean(spread) * hours, in MEUR
    covariance = total - systematic

so that systematic + covariance = total, with the sign convention of the shipped file: a positive
bias is a schedule that runs below the realised net load.

Usage: python3 code/regimes_decomp.py [root]
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from config import validated

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = ROOT
P = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv") for t in ["load", "wind", "pv"]}
b = P["load"][["ts", "y_net"]].copy()
for t in ["load", "wind", "pv"]:
    for c in [c for c in P[t].columns if "|" in c]:
        b[c] = P[t][c].values
mt = sorted(glob.glob(f"{G}/results/mt_preds/raw_nwp_[0-9]*.npz"))
S = np.stack([np.load(f)["single"] for f in mt]); M = np.stack([np.load(f)["multi"] for f in mt])
for j, t in enumerate(["load", "wind", "pv"]):
    b[f"numpy_single|{t}"] = S[:, :, j].mean(0)
    b[f"numpy_multi|{t}"] = M[:, :, j].mean(0)
b["ts"] = pd.to_datetime(b.ts, utc=True)
b = b.set_index("ts").sort_index()

da = json.load(open(f"{G}/data/da_entsoe_be.json"))
das = pd.Series({pd.to_datetime(int(k), unit="ms", utc=True): (float(v) if v is not None else np.nan)
                 for k, v in da.items()}).sort_index().resample("h").mean()


def drive(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d["MTU (UTC)"].str.split(" - ").str[0], format="%d/%m/%Y %H:%M:%S", utc=True)
    return pd.Series(pd.to_numeric(d["Day-ahead Price (EUR/MWh)"], errors="coerce").values,
                     index=t).resample("h").mean()


dr = pd.concat([drive(f"{G}/data/drive_b.csv"), drive(f"{G}/data/drive_a.csv")])
dr = dr[~dr.index.duplicated()]
dap = das.combine_first(dr).reindex(b.index)
pr = validated(pd.read_csv(f"{G}/data/extracts/imbprices.csv", parse_dates=["datetime"]))
pr["imbalanceprice"] = pd.to_numeric(pr["imbalanceprice"], errors="coerce")
imb = pr.set_index("datetime")["imbalanceprice"].resample("h").mean().reindex(b.index)
spread = imb - dap
ok = spread.notna()
b, dap, spread = b[ok], dap[ok], spread[ok]

monthly = spread.groupby(spread.index.to_period("M")).mean()
grp = pd.Series(index=spread.index, dtype=object)
grp[spread.index.to_period("M").isin(monthly[monthly > 0].index)] = "positive"
grp[spread.index.to_period("M").isin(monthly[monthly <= 0].index)] = "negative"

MODELS = {"Persistence frozen": "any|Persistence_new", "Persistence lag24": "any|Persistence_old",
          "Ridge with weather": "short|Ridge_nwp", "Ridge no weather": "long|Ridge_nowx",
          "Single-task neural": "numpy_single", "Multi-task": "numpy_multi"}
rows = []
for g in ["negative", "positive"]:
    idx = grp[grp == g].index
    sp = spread.reindex(idx)
    act = b.y_net.reindex(idx).values
    n = len(idx)
    for name, pre in MODELS.items():
        s = (b[f"{pre}|load"] - b[f"{pre}|wind"] - b[f"{pre}|pv"]).reindex(idx).values
        d = act - s
        bias = float(np.mean(act - s))
        total = float((d * sp.values).sum() / 1e6)
        systematic = bias * float(sp.mean()) * n / 1e6
        rows.append(dict(regime=g, model=name, mean_spread=float(sp.mean()), bias_MW=bias,
                         systematic_MEUR=systematic, covariance_MEUR=total - systematic,
                         total_MEUR=total))
R = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(R.round(3).to_string(index=False))
R.to_csv(f"{G}/results/settlement_regimes_decomp.csv", index=False)
print("wrote results/settlement_regimes_decomp.csv")
