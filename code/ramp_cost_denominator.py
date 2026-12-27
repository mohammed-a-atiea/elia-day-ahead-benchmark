"""Ramp-hour settlement decomposition: the numbers quoted in Section 5.6 and 6.

Cost is each schedule's imbalance term, the error priced at Elia's single imbalance price, split
into ramp and calm hours; the ramp and calm columns sum to the imbalance term of Table 9.

Ramp hours are the top quintile of absolute hourly net-load change, at or above 740 MW per hour,
as the paper defines them. For each schedule the script splits its imbalance cost and its error
volume into ramp and calm hours and reports the euro per megawatt-hour of error in each, plus the
share of its imbalance cost that arises in ramp hours.

Usage: python3 code/ramp_cost_denominator.py [root]
The optional root lets the same code be run against an archived tree to check that it reproduces
the numbers that tree shipped.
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
ok = imb.notna()
b, imb = b[ok], imb[ok]
act = b.y_net.values

# ramp hours: top quintile of absolute hourly net-load change, and at least 740 MW/h
ramp_mw = np.abs(np.diff(act, prepend=act[0]))
q80 = np.quantile(ramp_mw[1:], 0.80)
thr = max(740.0, q80)
ramp = ramp_mw >= thr
print("ramp threshold %.1f MW/h (top-quintile quantile %.1f), ramp hours %d of %d (%.1f%%)"
      % (thr, q80, int(ramp.sum()), len(ramp), 100 * ramp.mean()))

MODELS = {"Persistence frozen": "any|Persistence_new", "Persistence lag24": "any|Persistence_old",
          "Ridge with weather": "short|Ridge_nwp", "Ridge no weather": "long|Ridge_nowx",
          "Single-task neural": "numpy_single", "Multi-task": "numpy_multi"}
rows = []
for name, pre in MODELS.items():
    s = (b[f"{pre}|load"] - b[f"{pre}|wind"] - b[f"{pre}|pv"]).values
    d = act - s
    cost = d * imb.values / 1e6
    vol = np.abs(d)
    r, c = ramp, ~ramp
    sp = (imb - dap).values   # the day-ahead to imbalance spread, the quantity the cost prices
    rows.append(dict(model=name, ramp_hours=int(r.sum()), nonramp_hours=int(c.sum()),
                     ramp_mean_abs_spread=float(np.mean(np.abs(sp[r]))),
                     nonramp_mean_abs_spread=float(np.mean(np.abs(sp[c]))),
                     ramp_spread_sd=float(np.std(sp[r], ddof=1)),
                     nonramp_spread_sd=float(np.std(sp[c], ddof=1)),
                     ramp_mean_abs_error=float(np.mean(vol[r])),
                     nonramp_mean_abs_error=float(np.mean(vol[c])),
                     ramp_MEUR=cost[r].sum(), nonramp_MEUR=cost[c].sum(),
                     ramp_MWh=vol[r].sum(), nonramp_MWh=vol[c].sum(),
                     ramp_EUR_per_MWh=cost[r].sum() * 1e6 / vol[r].sum(),
                     nonramp_EUR_per_MWh=cost[c].sum() * 1e6 / vol[c].sum(),
                     ramp_share_of_cost=cost[r].sum() / cost.sum(),
                     ramp_share_of_volume=vol[r].sum() / vol.sum()))
R = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(R.round(3).to_string(index=False))
R.to_csv(f"{G}/results/ramp_cost_denominator.csv", index=False)
print("wrote results/ramp_cost_denominator.csv")
