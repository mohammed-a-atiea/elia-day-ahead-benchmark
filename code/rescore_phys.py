import os
"""Rescore the multi-task grid against the right target units.

mt_gate.py stored ytrue in *training-target* units (MW for load; implied 100 m speed for wind;
clear-sky index for PV on the physics sets) while storing predictions back-transformed to MW.
For the physics sets the wind and PV RMSE in mt_gate.csv therefore compared megawatts with a
dimensionless index. This script rescores every cell from the saved predictions against realised
megawatts, and reports the physics sets' intermediate quantities in their own units.
"""
import glob
import numpy as np, pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
ALIGNED = f"{G}/data/elia_aligned_hourly.csv"
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True); df.index = pd.to_datetime(df.index, utc=True)
tidx = pd.to_datetime(F.ts, utc=True)
capw = df["cap_wind_total_mw"].reindex(tidx).values
env = (df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0).reindex(tidx).values
mtest = ((F.delivery_day >= "2025-10-01") & (F.delivery_day <= "2026-10-25")).values
YMW = np.column_stack([F.y_load.values, F.y_wind.values, F.y_pv.values])[mtest]
YINT = np.column_stack([F.y_load.values, F.windv_t.values, F.kt_t.values])[mtest]
envT, capwT = env[mtest], capw[mtest]

def curve(v):
    v = np.asarray(v, float); o = np.zeros_like(v)
    a = (v >= 3) & (v < 12); o[a] = (v[a] ** 3 - 27) / 1701.0
    o[(v >= 12) & (v < 25)] = 1.0
    return o

def inv_curve(p):
    p = np.clip(p, 0, 1); v = np.zeros_like(p)
    a = (p > 0) & (p < 1); v[a] = (p[a] * 1701 + 27) ** (1/3); v[p >= 1] = 12.0
    return v

rows = []
for st in ["raw", "raw_nwp", "phys", "phys_nwp"]:
    files = sorted(glob.glob(f"{G}/results/mt_preds/{st}_[0-9]*.npz"))
    for f in files:
        sd = int(f.split("_")[-1].split(".")[0])
        z = np.load(f); S, P = z["single"], z["multi"]
        for j, tgt in enumerate(["load", "wind", "pv"]):
            for lab, A in (("single-task", S), ("multi-task", P)):
                rows.append(dict(set=st, seed=sd, model=lab, target=tgt,
                                 rmse_mw=float(np.sqrt(np.mean((YMW[:, j] - A[:, j]) ** 2))),
                                 mae_mw=float(np.mean(np.abs(YMW[:, j] - A[:, j])))))
        if st.startswith("phys"):
            ok = envT > 50
            ktS = np.clip(S[:, 2], 0, 1.2)[ok] / envT[ok]; ktP = np.clip(P[:, 2], 0, 1.2)[ok] / envT[ok]
            vS = inv_curve(S[:, 1] / capwT); vP = inv_curve(P[:, 1] / capwT)
            rows.append(dict(set=st, seed=sd, model="single-task", target="kt",
                             rmse_mw=float(np.sqrt(np.mean((F.kt_t.values[mtest][ok] - ktS) ** 2))), mae_mw=np.nan))
            rows.append(dict(set=st, seed=sd, model="multi-task", target="kt",
                             rmse_mw=float(np.sqrt(np.mean((F.kt_t.values[mtest][ok] - ktP) ** 2))), mae_mw=np.nan))
            rows.append(dict(set=st, seed=sd, model="single-task", target="v100",
                             rmse_mw=float(np.sqrt(np.mean((F.windv_t.values[mtest] - vS) ** 2))), mae_mw=np.nan))
            rows.append(dict(set=st, seed=sd, model="multi-task", target="v100",
                             rmse_mw=float(np.sqrt(np.mean((F.windv_t.values[mtest] - vP) ** 2))), mae_mw=np.nan))
R = pd.DataFrame(rows)
R.to_csv(f"{G}/results/mt_gate_rescored.csv", index=False)
S = R.groupby(["set", "target", "model"]).rmse_mw.mean().unstack()
print(S.round(1).to_string())
# intermediate-quantity baselines
kt = F.kt_t.values[mtest]; ktL = F.kt_L0.values[mtest]; v = F.windv_t.values[mtest]; vL = F.windv_L0.values[mtest]
print("\nPV clear-sky index (all %d test hours): zero %.4f  persistence-at-L %.4f" % (
    mtest.sum(), np.sqrt(np.mean(kt ** 2)), np.sqrt(np.mean((ktL - kt) ** 2))))
print("Implied 100 m speed: zero %.2f m/s  persistence-at-L %.2f m/s" % (
    np.sqrt(np.mean(v ** 2)), np.sqrt(np.mean((vL - v) ** 2))))
print("\nrealised test means: load %.1f  wind %.1f  pv %.1f MW" % (YMW[:,0].mean(), YMW[:,1].mean(), YMW[:,2].mean()))
print("realised test sd:    load %.1f  wind %.1f  pv %.1f MW" % (YMW[:,0].std(), YMW[:,1].std(), YMW[:,2].std()))
