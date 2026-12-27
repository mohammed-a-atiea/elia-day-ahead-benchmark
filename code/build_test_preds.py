"""Assemble results/test_preds.csv, the per-hour prediction file Figure 3 draws.

Figure 3 plots observed against the persistence and short-window ridge forecasts over the test
block, and the file it reads had no producer in the tree. Everything it holds is already written
by the runs that do have producers, so this script only gathers them:

  Persistence|{target}_mw     the lag-24 h persistence arm, from results/preds_clean_{target}.csv
  Ridge_nowx|{target}_mw      long window, no weather
  Ridge_nwp|{target}_mw       short window, day-1 forecast
  MLP_nwp|{target}_mw         short window, day-1 forecast, neural
  MultiTask_nwp|{target}      the ten-seed mean of the raw + nwp multi-task net (results/mt_preds)

Usage: python3 code/build_test_preds.py
"""
import glob, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = ROOT
P = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv") for t in ["load", "wind", "pv"]}
out = pd.DataFrame(index=pd.to_datetime(P["load"].ts, utc=True))
out.index.name = "ts"
for t in ["load", "wind", "pv"]:
    d = P[t]
    out[f"Persistence|{t}_mw"] = d[f"any|Persistence_old|{t}"].values
    out[f"Ridge_nowx|{t}_mw"] = d[f"long|Ridge_nowx|{t}"].values
    out[f"Ridge_nwp|{t}_mw"] = d[f"short|Ridge_nwp|{t}"].values
    out[f"MLP_nwp|{t}_mw"] = d[f"short|MLP_nwp|{t}"].values

mt = sorted(glob.glob(f"{G}/results/mt_preds/raw_nwp_[0-9]*.npz"))
if mt:
    M = np.stack([np.load(f)["multi"] for f in mt])
    for j, t in enumerate(["load", "wind", "pv"]):
        out[f"MultiTask_nwp|{t}"] = M[:, :, j].mean(0)

out.to_csv(f"{G}/results/test_preds.csv")
print("wrote results/test_preds.csv", out.shape, "from", len(mt), "multi-task seeds")
print(out.head(2).to_string())
