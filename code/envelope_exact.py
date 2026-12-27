import os
"""Exact envelope arithmetic for the physics PV gain: the back-transform is PV = kt * env hour by hour,
so the megawatt error is (kt_pred - kt_true) * env with no approximation. Compare the mean-envelope
approximation with the hour-by-hour calculation and locate where the gain sits."""
import glob
import numpy as np, pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
df = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True); tidx = pd.to_datetime(F.ts, utc=True)
env = (df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0).reindex(tidx).values
m = ((F.delivery_day >= "2025-10-01") & (F.delivery_day <= "2026-10-25")).values
envT = env[m]; kt = F.kt_t.values[m]; pv = F.y_pv.values[m]
fs = sorted(glob.glob(f"{G}/results/mt_preds/phys_[0-9]*.npz"))
S = np.stack([np.load(f)["single"][:, 2] for f in fs]); M = np.stack([np.load(f)["multi"][:, 2] for f in fs])
ks = S / np.maximum(envT, 1e-9); km = M / np.maximum(envT, 1e-9)
o = envT > 500
rs = np.sqrt(np.mean((ks[:, o] - kt[o]) ** 2, 1)); rm = np.sqrt(np.mean((km[:, o] - kt[o]) ** 2, 1))
mean_env = envT[o].mean()
print("mean-envelope approximation: %.0f MW" % ((rs.mean() - rm.mean()) * mean_env))
# exact: rebuild the megawatt error hour by hour from the index error and the envelope
ex_s = np.sqrt(np.mean(((ks[:, o] - kt[o]) * envT[o]) ** 2, 1))
ex_m = np.sqrt(np.mean(((km[:, o] - kt[o]) * envT[o]) ** 2, 1))
print("hour-by-hour envelope:      %.0f MW  (single %.1f, multi %.1f)" % (
    (ex_s.mean() - ex_m.mean()), ex_s.mean(), ex_m.mean()))
obs = np.sqrt(np.mean((pv[o] - M[:, o]) ** 2, 1)) - np.sqrt(np.mean((pv[o] - S[:, o]) ** 2, 1))
print("observed megawatt gain:     %.0f MW" % obs.mean())
# where the gain sits, by clear-sky envelope tercile
q = np.percentile(envT[o], [33.3, 66.7])
for lo, hi, lab in [(envT[o].min(), q[0], "low"), (q[0], q[1], "middle"), (q[1], envT[o].max(), "high")]:
    s = (envT[o] >= lo) & (envT[o] < hi)
    print("  %-6s envelope %5.0f-%5.0f MW, %4d h: index RMSE %.3f -> %.3f, MW gain %6.0f" % (
        lab, lo, hi, s.sum(), np.sqrt(np.mean((ks[:, o][:, s] - kt[o][s]) ** 2)),
        np.sqrt(np.mean((km[:, o][:, s] - kt[o][s]) ** 2)),
        (np.sqrt(np.mean(((ks[:, o][:, s] - kt[o][s]) * envT[o][s]) ** 2, 1)).mean()
         - np.sqrt(np.mean(((km[:, o][:, s] - kt[o][s]) * envT[o][s]) ** 2, 1)).mean())))
