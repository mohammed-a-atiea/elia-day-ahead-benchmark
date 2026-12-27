import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import numpy as np, pandas as pd, glob, os, json
d = pd.read_csv(os.path.join(RESULTS, "mt_seeds.csv"))
sets = ["raw","physics","short_base","short_nwp","honest","perfect"]
targets = ["load","wind","pv"]
out = []
rng = np.random.default_rng(7)
for s in sets:
    for k in targets:
        sub = d[(d.set==s)&(d.target==k)]
        sng = sub[sub.model=="single-task"].sort_values("seed")
        mul = sub[sub.model=="multi-task"].sort_values("seed")
        dif = mul.rmse.values - sng.rmse.values
        # bootstrap on test hours, block length 168
        preds = []
        for sd in range(10):
            z = np.load(os.path.join(RESULTS, "preds_mt", f"{s}_{sd}.npz"))
            j = targets.index(k)
            preds.append((z["single"][:,j], z["multi"][:,j], z["ytrue"][:,j]))
        n = len(preds[0][0]); L = 168
        nb = int(np.ceil(n/L))
        boots = np.empty(2000)
        for b in range(2000):
            starts = rng.integers(0, n-L+1, nb)
            ix = np.concatenate([np.arange(st, st+L) for st in starts])[:n]
            rs = np.mean([np.sqrt(np.mean((p[2][ix]-p[0][ix])**2)) for p in preds])
            rm = np.mean([np.sqrt(np.mean((p[2][ix]-p[1][ix])**2)) for p in preds])
            boots[b] = rm - rs
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append(dict(set=s, target=k,
            single_rmse=round(sng.rmse.mean(),1), single_sd=round(sng.rmse.std(ddof=1),1),
            multi_rmse=round(mul.rmse.mean(),1), multi_sd=round(mul.rmse.std(ddof=1),1),
            single_mae=round(sng.mae.mean(),1), multi_mae=round(mul.mae.mean(),1),
            diff=round(dif.mean(),1), diff_sd=round(dif.std(ddof=1),1),
            ci_lo=round(lo,1), ci_hi=round(hi,1),
            wins=int((dif<0).sum()), losses=int((dif>0).sum()),
            sign_flip=bool((dif.min()<0) and (dif.max()>0))))
r = pd.DataFrame(out)
r["pct"] = (100*r["diff"]/r["single_rmse"]).round(1)
r.to_csv(os.path.join(RESULTS, "mt_seeds_summary.csv"), index=False)
pd.set_option("display.width", 200)
print(r.to_string(index=False))
print("\ncells where multi-task worse on mean:", int((r["diff"]>0).sum()), "of", len(r))
print("cells with CI entirely above zero:", int((r.ci_lo>0).sum()))
print("cells with CI entirely below zero:", int((r.ci_hi<0).sum()))
print("cells whose CI spans zero:", int(((r.ci_lo<0)&(r.ci_hi>0)).sum()))
print("cells where the sign flips across seeds:", int(r.sign_flip.sum()))
print("largest gain %:", r.pct.min(), "largest loss %:", r.pct.max())
