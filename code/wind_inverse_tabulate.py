"""Tabulate the wind-inverse sensitivity runs into the two result files the paper cites.

code/wind_inverse_sensitivity.py writes one JSON per run, results/wind_inv_<mode>_s<seed>.json.
This step collects them into the two tables of the paper:
  results/wind_inverse_sensitivity.csv  the five treatments at the reference seed
  results/wind_inverse_mlp_seeds.csv    the network at three seeds under the published treatment

Run the five treatments and the three seeds first, for example:
  for m in base_low base_high excl incl_low incl_high; do python3 code/wind_inverse_sensitivity.py $m; done
  for s in 43 44; do MLPSEED=$s python3 code/wind_inverse_sensitivity.py base_low; done
  python3 code/wind_inverse_tabulate.py
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import result

MODES = [("base_low", "Low branch, ambiguous hour excluded from the fit (as published)"),
         ("base_high", "Cut-out branch, hour excluded from the fit"),
         ("excl", "Hour treated as missing and dropped from the transformed series"),
         ("incl_low", "Low branch, hour kept in the fit"),
         ("incl_high", "Cut-out branch, hour kept in the fit")]
REF_SEED = 42
SEEDS = [42, 43, 44]


def load(mode, seed):
    p = result("wind_inv_%s_s%d.json" % (mode, seed))
    if not os.path.exists(p):
        sys.exit("missing %s: run code/wind_inverse_sensitivity.py %s with MLPSEED=%d first"
                 % (p, mode, seed))
    return json.load(open(p))


rows = []
for mode, desc in MODES:
    d = load(mode, REF_SEED)
    rows.append({"treatment": mode, "description": desc,
                 "persistence_rmse_mw": d["Persistence"],
                 "ridge_rmse_mw": d["Ridge"],
                 "mlp_rmse_mw": d["MLP"],
                 "n_train_rows": d["n_train_rows"]})
pd.DataFrame(rows).to_csv(result("wind_inverse_sensitivity.csv"), index=False,
                          lineterminator="\r\n")

seeds = [{"mlp_seed": s, "mlp_rmse_mw": load("base_low", s)["MLP"]} for s in SEEDS]
pd.DataFrame(seeds).to_csv(result("wind_inverse_mlp_seeds.csv"), index=False,
                           lineterminator="\r\n")
print("wrote results/wind_inverse_sensitivity.csv and results/wind_inverse_mlp_seeds.csv")
