"""Net-load error decomposition into component variances and covariances."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import numpy as np, pandas as pd, json
z = np.load(os.path.join(RESULTS, "baselines2_preds.npz"))
T = ["load_mw", "wind_mw", "pv_mw"]
out = []
for model in ["Ridge", "MLP (64-32)", "Gradient boosting", "Persistence (24 h)"]:
    y = {t: z[f"short_nwp|{t}|y"] for t in T}
    p = {t: z[f"short_nwp|{t}|{model}"] for t in T}
    e = {t: y[t] - p[t] for t in T}
    v = {t: np.var(e[t], ddof=1) for t in T}
    c = {(a, b): np.cov(e[a], e[b], ddof=1)[0, 1] for a, b in [("load_mw","wind_mw"),("load_mw","pv_mw"),("wind_mw","pv_mw")]}
    en = e["load_mw"] - e["wind_mw"] - e["pv_mw"]
    vn = np.var(en, ddof=1)
    terms = {"load": v["load_mw"], "wind": v["wind_mw"], "pv": v["pv_mw"],
             "-2cov(l,w)": -2*c[("load_mw","wind_mw")], "-2cov(l,p)": -2*c[("load_mw","pv_mw")],
             "+2cov(w,p)": 2*c[("wind_mw","pv_mw")]}
    row = dict(model=model, sd_load=np.sqrt(v["load_mw"]), sd_wind=np.sqrt(v["wind_mw"]),
               sd_pv=np.sqrt(v["pv_mw"]), sd_net=np.sqrt(vn),
               net_rmse=np.sqrt(np.mean(en**2)),
               r_lw=c[("load_mw","wind_mw")]/np.sqrt(v["load_mw"]*v["wind_mw"]),
               r_lp=c[("load_mw","pv_mw")]/np.sqrt(v["load_mw"]*v["pv_mw"]),
               r_wp=c[("wind_mw","pv_mw")]/np.sqrt(v["wind_mw"]*v["pv_mw"]))
    for k, val in terms.items(): row["share_" + k] = 100*val/vn
    row["sum_sd_if_indep"] = np.sqrt(sum(v.values()))
    out.append(row)
r = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(r.round(2).to_string(index=False))
r.to_csv(os.path.join(RESULTS, "netload_covariance.csv"), index=False)
