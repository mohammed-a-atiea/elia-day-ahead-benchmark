import os
"""Two-stage settlement at the gate-closure origin.

Day-ahead term: the scheduled net load S bought at the Belgian day-ahead price, sum S * P_DA.
Imbalance term: the residual (A - S) settled at Elia's single imbalance price.
Total = DA + IMB. Ranks exclude perfect foresight. Paired moving-block bootstrap on every pairwise
difference in total cost.
"""
import glob, json, itertools
import numpy as np, pandas as pd
from config import validated

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G
P = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv") for t in ["load", "wind", "pv"]}
b = P["load"][["ts", "delivery_day", "y_load", "y_wind", "y_pv", "y_net"]].copy()
for t in ["load", "wind", "pv"]:
    for c in [c for c in P[t].columns if "|" in c]: b[c] = P[t][c].values
mt = sorted(glob.glob(f"{G}/results/mt_preds/raw_nwp_[0-9]*.npz"))
S = np.stack([np.load(f)["single"] for f in mt]); M = np.stack([np.load(f)["multi"] for f in mt])
for j, t in enumerate(["load", "wind", "pv"]):
    b[f"numpy_single|{t}"] = S[:, :, j].mean(0); b[f"numpy_multi|{t}"] = M[:, :, j].mean(0)
b["oracle|load"], b["oracle|wind"], b["oracle|pv"] = b.y_load, b.y_wind, b.y_pv
# Elia's published day-ahead forecast, an operational reference rather than a competitor
el = pd.read_csv(f"{G}/results/preds_clean_elia.csv")
el["ts"] = pd.to_datetime(el.ts, utc=True)
el = el.set_index("ts").reindex(pd.to_datetime(b.ts, utc=True))
for t in ["load", "wind", "pv"]:
    b[f"elia|{t}"] = el[f"elia|{t}"].values
b["ts"] = pd.to_datetime(b.ts, utc=True); b = b.set_index("ts").sort_index()

# day-ahead price: archive json, completed from the two Drive exports where it has gaps
da = json.load(open(f"{G}/data/da_entsoe_be.json"))
_vals = {pd.to_datetime(int(k), unit="ms", utc=True): (float(v) if v is not None else np.nan)
         for k, v in da.items()}
das = pd.Series(_vals).sort_index()
das = das.resample("h").mean()
def drive(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d["MTU (UTC)"].str.split(" - ").str[0], format="%d/%m/%Y %H:%M:%S", utc=True)
    return pd.Series(pd.to_numeric(d["Day-ahead Price (EUR/MWh)"], errors="coerce").values, index=t).resample("h").mean()
dr = pd.concat([drive(f"{G}/data/drive_b.csv"), drive(f"{G}/data/drive_a.csv")]).sort_index()
dr = dr[~dr.index.duplicated()]
dap = das.combine_first(dr).reindex(b.index)
print("DA coverage from archive %d, after Drive completion %d of %d" % (
    int(das.reindex(b.index).notna().sum()), int(dap.notna().sum()), len(b)))

pr = validated(pd.read_csv(f"{G}/data/extracts/imbprices.csv", parse_dates=["datetime"]))
pr["imbalanceprice"] = pd.to_numeric(pr["imbalanceprice"], errors="coerce")
imb = pr.set_index("datetime")["imbalanceprice"].resample("h").mean().reindex(b.index)
ok = dap.notna() & imb.notna()
b, dap, imb = b[ok], dap[ok], imb[ok]
print("settled hours %d  mean DA %.1f  mean imbalance %.1f EUR/MWh" % (len(b), dap.mean(), imb.mean()))

MODELS = {"Persistence (same hour, previous day)": "any|Persistence_old",
          "Persistence (frozen at the cutoff)": "any|Persistence_new",
          "Ridge, with weather": "short|Ridge_nwp",
          "Ridge, no weather": "long|Ridge_nowx",
          "Single-task neural net, with weather": "numpy_single",
          "Multi-task net, with weather": "numpy_multi",
          "Elia day-ahead forecast (operator reference)": "elia",
          "Perfect foresight": "oracle"}
act = b.y_net.values; rows, tot = [], {}
for name, pre in MODELS.items():
    s = (b[f"{pre}|load"] - b[f"{pre}|wind"] - b[f"{pre}|pv"]).values
    delta = act - s
    da_term = (s * dap.values).sum() / 1e6
    imb_s = (delta * imb.values).sum() / 1e6
    tot[name] = s * dap.values + delta * imb.values
    rows.append(dict(model=name, net_rmse=float(np.sqrt(np.mean(delta ** 2))), bias=float(np.mean(s - act)),
                     DA=da_term, IMB=imb_s, TOT=da_term + imb_s,
                     imb_short=float((delta * imb.values)[delta > 0].sum() / 1e6),
                     imb_long=float((delta * imb.values)[delta < 0].sum() / 1e6),
                     vol_TWh=float(s.sum() / 1e6), abs_imbal_GWh=float(np.abs(delta).sum() / 1e3),
                     eur_per_scheduled_MWh=float((da_term + imb_s) * 1e6 / s.sum())))
R = pd.DataFrame(rows)
ranked = R[R.model != "Perfect foresight"].copy()
ranked["rank_TOT"] = ranked.TOT.rank().astype(int); ranked["rank_RMSE"] = ranked.net_rmse.rank().astype(int)
R = pd.concat([ranked.sort_values("TOT"), R[R.model == "Perfect foresight"]]).reset_index(drop=True)
pd.set_option("display.width", 250)
print(R.round(1).to_string(index=False))
R.to_csv(f"{G}/results/settlement_gate_two_stage.csv", index=False)
print("\nSpearman rank correlation RMSE vs total cost: %.3f" % ranked.net_rmse.corr(ranked.TOT, method="spearman"))

# pairwise bootstrap on total-cost differences
BLOCK, B = 168, 2000
n = len(b); nb = int(np.ceil(n / BLOCK)); rng = np.random.default_rng(23)
idx = [(rng.integers(0, n, nb)[:, None] + np.arange(BLOCK)[None, :]).ravel() % n for _ in range(B)]
out = []
for a, c in itertools.combinations(list(MODELS), 2):
    d = tot[a] - tot[c]
    reps = np.array([d[i].sum() / 1e6 for i in idx])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    out.append(dict(a=a, b=c, diff_MEUR=d.sum() / 1e6, lo=lo, hi=hi,
                    resolved="yes" if (lo > 0 or hi < 0) else "no"))
O = pd.DataFrame(out).sort_values("diff_MEUR")
print("\npairwise total-cost differences, paired moving-block bootstrap (168 h, %d replicates)" % B)
print(O.round(1).to_string(index=False))
O.to_csv(f"{G}/results/settlement_gate_pairs.csv", index=False)
print("\nresolved %d of %d pairs" % ((O.resolved == "yes").sum(), len(O)))
