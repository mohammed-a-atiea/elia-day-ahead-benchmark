import os
"""Settlement at the gate-closure origin on the pre-declared model set, Elia single imbalance price.

Cost = sum over hours of (realised net load - forecast net load) * imbalanceprice, in EUR. A positive
difference means the schedule was short and pays the price; a negative one means long and is paid it.
Paired moving-block bootstrap on the cost differences between models.
"""
import glob
import numpy as np, pandas as pd
from config import validated

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G
P = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv") for t in ["load", "wind", "pv"]}
base = P["load"][["ts", "delivery_day", "y_load", "y_wind", "y_pv", "y_net"]].copy()
for t in ["load", "wind", "pv"]:
    for c in [c for c in P[t].columns if "|" in c]:
        base[c] = P[t][c].values
mt = sorted(glob.glob(f"{G}/results/mt_preds/raw_nwp_[0-9]*.npz"))
S = np.stack([np.load(f)["single"] for f in mt]); M = np.stack([np.load(f)["multi"] for f in mt])
for j, t in enumerate(["load", "wind", "pv"]):
    base[f"numpy_single|{t}"] = S[:, :, j].mean(0)
    base[f"numpy_multi|{t}"] = M[:, :, j].mean(0)
base["oracle|load"] = base.y_load; base["oracle|wind"] = base.y_wind; base["oracle|pv"] = base.y_pv

# Elia's own published day-ahead forecast, an operational reference rather than a competitor
el = pd.read_csv(f"{G}/results/preds_clean_elia.csv")
el["ts"] = pd.to_datetime(el.ts, utc=True)
el = el.set_index("ts").reindex(pd.to_datetime(base.ts, utc=True))
for t in ["load", "wind", "pv"]:
    base[f"elia|{t}"] = el[f"elia|{t}"].values

pr = validated(pd.read_csv(f"{G}/data/extracts/imbprices.csv", parse_dates=["datetime"]))
pr["imbalanceprice"] = pd.to_numeric(pr["imbalanceprice"], errors="coerce")
hourly = pr.set_index("datetime")["imbalanceprice"].resample("h").mean()
base["ts"] = pd.to_datetime(base.ts, utc=True)
base = base.set_index("ts")
price = hourly.reindex(base.index)
print("price coverage %d of %d test hours" % (price.notna().sum(), len(base)))
base = base[price.notna()]; price = price.dropna()

MODELS = {
    "Persistence (frozen at the cutoff)": "any|Persistence_new",
    "Persistence (same hour, previous day)": "any|Persistence_old",
    "Ridge, no weather": "long|Ridge_nowx",
    "Ridge, with weather": "short|Ridge_nwp",
    "Multi-task net, with weather": "numpy_multi",
    "Single-task neural net, with weather": "numpy_single",
    "Elia day-ahead forecast (operator reference)": "elia",
    "Perfect foresight": "oracle",
}
net_act = base.y_net.values
rows, costs = [], {}
for name, pre in MODELS.items():
    net_fc = (base[f"{pre}|load"] - base[f"{pre}|wind"] - base[f"{pre}|pv"]).values
    delta = net_act - net_fc
    cost = delta * price.values
    costs[name] = cost
    rows.append(dict(model=name, net_rmse=float(np.sqrt(np.mean(delta ** 2))),
                     net_mae=float(np.mean(np.abs(delta))), bias=float(np.mean(net_act - net_fc)),
                     cost_meur=float(cost.sum() / 1e6), abs_gwh=float(np.abs(delta).sum() / 1e3),
                     eur_per_mwh=float(cost.sum() / np.abs(delta).sum()),
                     short_gwh=float(delta[delta > 0].sum() / 1e3),
                     long_gwh=float(-delta[delta < 0].sum() / 1e3),
                     cost_short=float(cost[delta > 0].sum() / 1e6),
                     cost_long=float(cost[delta < 0].sum() / 1e6)))
R = pd.DataFrame(rows).sort_values("cost_meur")
R["rank_cost"] = R.cost_meur.rank().astype(int); R["rank_rmse"] = R.net_rmse.rank().astype(int)
print(R.round(2).to_string(index=False))
R.to_csv(f"{G}/results/settlement_gate.csv", index=False)

# paired moving-block bootstrap on cost differences against the best model
BLOCK, B = 168, 2000
n = len(price); nb = int(np.ceil(n / BLOCK)); rng = np.random.default_rng(11)
best = R.model.iloc[0]
print("\npaired moving-block bootstrap, %d-hour blocks, %d replicates" % (BLOCK, B))
idx_store = []
for b in range(B):
    st = rng.integers(0, n, nb); idx_store.append((st[:, None] + np.arange(BLOCK)[None, :]).ravel() % n)
out = []
for name in MODELS:
    if name == best: continue
    d = costs[name] - costs[best]
    reps = np.array([d[idx].sum() / 1e6 for idx in idx_store])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    out.append(dict(comparison=f"{name} minus {best}", diff_meur=d.sum() / 1e6, lo=lo, hi=hi,
                    resolved="yes" if (lo > 0 or hi < 0) else "no"))
pd.set_option("display.width", 200)
print(pd.DataFrame(out).round(2).to_string(index=False))
pd.DataFrame(out).to_csv(f"{G}/results/settlement_gate_paired.csv", index=False)
print("\nmean imbalance price %.1f EUR/MWh, sd %.1f, min %.0f, max %.0f" % (
    price.mean(), price.std(), price.min(), price.max()))
