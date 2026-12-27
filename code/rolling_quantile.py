"""Rolling quantile selection on a trailing window, settled at realised day-ahead prices.

Rewired (2026-12): the earlier version settled at the documented constant of 80 EUR/MWh and
never touched da_price, which is why it reported ~5.3 bn against the ~7.4 bn of the fixed-level
table. It now reuses quantile_cost.py's features, splits, prices and cost function verbatim.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import numpy as np, pandas as pd

src = open(os.path.join(RESULTS, "quantile_cost.py")).read()
ns = {"__name__": "qc"}
exec(src[:src.index("# ---------- tau from theory")], ns)   # features, splits, prices, models
cost, to_mw, train_qmlp = ns["cost"], ns["to_mw"], ns["train_qmlp"]
Xtr, Ytr, Xva, Yva, Xte = ns["Xtr"], ns["Ytr"], ns["Xva"], ns["Yva"], ns["Xte"]
P, yva, yte = ns["P"], ns["yva"], ns["yte"]
inc_v, dec_v, DA_V = ns["inc_v"], ns["dec_v"], ns["DA_V"]
inc_t, dec_t, DA_T = ns["inc_t"], ns["dec_t"], ns["DA_T"]

taus = [round(t, 2) for t in np.arange(0.50, 0.96, 0.05)]
pv_val = {t: to_mw(train_qmlp(Xtr, Ytr, Xva, Yva, t)(Xva)) for t in taus}
pv_test = {t: to_mw(train_qmlp(Xtr, Ytr, Xva, Yva, t)(Xte)) for t in taus}
val_cost = {t: cost(pv_val[t], yva, inc_v, dec_v, DA_V) for t in taus}
tau_val = min(val_cost, key=val_cost.get)
print("validation-optimal tau:", tau_val, {k: round(v, 1) for k, v in val_cost.items()})

B = 720
n = len(yte)
chosen, total = [], 0.0
for start in range(0, n, B):
    end = min(start + B, n)
    if start == 0:
        tau_use = tau_val
    else:
        # select on the realised trailing window, using the same train-fitted models
        trail = slice(max(0, start - B), start)
        cs = {t: cost(pv_test[t][trail], yte[trail], inc_t[trail], dec_t[trail], DA_T[trail])
              for t in taus}
        tau_use = min(cs, key=cs.get)
    chosen.append(tau_use)
    total += cost(pv_test[tau_use][start:end], yte[start:end], inc_t[start:end], dec_t[start:end],
                  DA_T[start:end])
print("blocks", len(chosen), "taus chosen", chosen)
print("rolling-selected test cost %.1f M EUR" % total)
for t in sorted(set([tau_val, 0.50, 0.55, 0.95])):
    print("fixed tau %.2f  %.1f M EUR" % (t, cost(pv_test[t], yte, inc_t, dec_t, DA_T)))
print("mean forecast  %.1f M EUR" % cost(to_mw(ns["train_mean"](Xtr, Ytr, Xva, Yva)(Xte)), yte, inc_t, dec_t, DA_T))
pd.DataFrame({"block": range(len(chosen)), "tau": chosen}).to_csv(os.path.join(RESULTS, "rolling_tau.csv"), index=False)
