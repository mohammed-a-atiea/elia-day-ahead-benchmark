"""Complete settlement: DA energy cost of scheduled volume + imbalance settlement.
DA prices unreachable, so the DA term is a documented constant with exact sensitivity.
Bias for the debiased variant is estimated on the VALIDATION window only."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import numpy as np
import pandas as pd
import da_price
from sklearn.metrics import mean_squared_error

exec(open(os.path.join(RESULTS, "dispatch_cost.py")).read().split("# ---- prices")[0])

pr = pd.read_csv(IMB, parse_dates=["datetime"])
pr = pr.set_index("datetime").sort_index()
for c in ["marginalincrementalprice", "marginaldecrementalprice"]:
    pr[c] = pd.to_numeric(pr[c], errors="coerce")
hourly = pr[["marginalincrementalprice", "marginaldecrementalprice"]].resample("h").mean().reindex(common)
inc, dec = hourly.marginalincrementalprice.values, hourly.marginaldecrementalprice.values

act = pd.DataFrame({k: smap[k].reindex(common) for k in smap})
net_act = (act.load_mw - act.wind_mw - act.pv_mw).values


def net_fc(m, idx):
    return (PRED[(m, "load_mw")].reindex(idx).values - PRED[(m, "wind_mw")].reindex(idx).values
            - PRED[(m, "pv_mw")].reindex(idx).values)


def net_val(m):
    i = PRED_VAL[(m, "load_mw")].index
    return (PRED_VAL[(m, "load_mw")].reindex(i).values - PRED_VAL[(m, "wind_mw")].reindex(i).values
            - PRED_VAL[(m, "pv_mw")].reindex(i).values), i


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def settle(nf, c_da):
    d = net_act - nf
    da = np.nansum(np.asarray(c_da) * nf) / 1e6
    imb = np.nansum(np.where(d > 0, d * inc, d * dec)) / 1e6
    return da, imb, da + imb


# ---- bias from validation only ----------------------------------------------
bias = {}
for m in MODELS:
    v, vi = net_val(m)
    a = (smap["load_mw"].reindex(vi).values - smap["wind_mw"].reindex(vi).values
         - smap["pv_mw"].reindex(vi).values)
    bias[m] = float(np.mean(v - a))
print("validation-window net-load bias (MW):", {k: round(v, 1) for k, v in bias.items()})
print("validation hours:", len(net_val(MODELS[0])[0]))

C_DA = da_price.rate(common)   # realised day-ahead series if cached or a token is set, else the constant
rows = []
for m in MODELS:
    nf = net_fc(m, common)
    da, imb, tot = settle(nf, C_DA)
    nfd = nf - bias[m]
    da2, imb2, tot2 = settle(nfd, C_DA)
    rows.append({"model": m, "RMSE": mean_squared_error(net_act, nf) ** 0.5,
                 "DA_MEUR": da, "IMB_MEUR": imb, "TOTAL_MEUR": tot,
                 "RMSE_debiased": mean_squared_error(net_act, nfd) ** 0.5,
                 "DA_MEUR_db": da2, "IMB_MEUR_db": imb2, "TOTAL_MEUR_db": tot2})
da_p, imb_p, tot_p = settle(net_act, C_DA)
rows.append({"model": "Perfect foresight", "RMSE": 0.0, "DA_MEUR": da_p, "IMB_MEUR": imb_p,
             "TOTAL_MEUR": tot_p, "RMSE_debiased": 0.0, "DA_MEUR_db": da_p,
             "IMB_MEUR_db": 0.0, "TOTAL_MEUR_db": da_p})
res = pd.DataFrame(rows)
res["rank_RMSE"] = res.RMSE.rank().astype(int)
res["rank_cost"] = res.TOTAL_MEUR.rank().astype(int)
res["rank_RMSE_db"] = res.RMSE_debiased.rank().astype(int)
res["rank_cost_db"] = res.TOTAL_MEUR_db.rank().astype(int)

print(f"\n=== complete settlement, DA = {C_DA} EUR/MWh ===")
print(res.round(1).to_string(index=False))
print("\nSpearman RMSE vs complete cost: %.3f" % spearman(res.RMSE, res.TOTAL_MEUR))
print("Spearman (debiased) RMSE vs complete cost: %.3f" % spearman(res.RMSE_debiased, res.TOTAL_MEUR_db))

print("\n=== DA-price sensitivity of the complete total (M EUR) ===")
# With the constant fallback the sweep varies that constant; with a realised series the sweep is
# meaningless and only the realised totals are reported.
sweep = [40, 60, 80, 100, 120] if np.isscalar(C_DA) else []
sens = []
for c in sweep:
    row = {"DA_price": c}
    for m in MODELS:
        row[m] = round(settle(net_fc(m, common), c)[2], 1)
    row["perfect"] = round(settle(net_act, c)[2], 1)
    row["spearman"] = round(spearman([mean_squared_error(net_act, net_fc(m, common)) ** 0.5 for m in MODELS],
                                     [settle(net_fc(m, common), c)[2] for m in MODELS]), 3)
    sens.append(row)
sens = pd.DataFrame(sens)
print(sens.to_string(index=False))

print("\n=== exact crossings (EUR/MWh) ===")
V = {m: net_fc(m, common).sum() / 1e6 for m in MODELS}
I = {}
for m in MODELS:
    d = net_act - net_fc(m, common)
    I[m] = np.nansum(np.where(d > 0, d * inc, d * dec)) / 1e6
names = list(MODELS)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        if abs(V[a] - V[b]) > 1e-9:
            cs = (I[b] - I[a]) / (V[a] - V[b])
            if 0 < cs < 400:
                print(f"  {a} vs {b}: {cs:.1f}")
print("scheduled volume (TWh):", {k: round(v, 3) for k, v in V.items()})
res.to_csv(os.path.join(RESULTS, "dispatch_full.csv"), index=False)
sens.to_csv(os.path.join(RESULTS, "dispatch_da_sensitivity.csv"), index=False)
