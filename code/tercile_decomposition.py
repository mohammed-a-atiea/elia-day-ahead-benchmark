"""Clear-sky tercile decomposition of the photovoltaic index gain: the numbers in Section 5.2.

The index gain is measured inside three terciles of the clear-sky envelope, cut from the hours whose
envelope exceeds 500 MW, and reported both in index units and in megawatts. The envelope is
reconstructed from the shipped feature file as realised output divided by the realised index, which
is how it was built.

Usage: python3 code/tercile_decomposition.py [root]
"""
import glob, os, sys
import numpy as np, pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = ROOT
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
m = (F.delivery_day >= "2025-10-01") & (F.delivery_day <= "2026-10-25")
d = F.loc[m].reset_index(drop=True)
kt = d["kt_t"].values
ypv = d["y_pv"].values
# the envelope is taken from the assembled hourly file, which is where it was built, rather than
# reconstructed through the feature file
al = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
al.index = pd.to_datetime(al.index, utc=True)
env = (al["cap_pv_mw"] * al["poa_clear_max_hourly_wm2"] / 1000.0).reindex(pd.DatetimeIndex(d.ts)).values

files = sorted(glob.glob(f"{G}/results/mt_preds/phys_[0-9]*.npz"))
S = np.stack([np.load(f)["single"] for f in files])
M = np.stack([np.load(f)["multi"] for f in files])
j = ["load", "wind", "pv"].index("pv")

daylight = env >= 100.0
sel = env > 500.0
edges = np.quantile(env[sel], [1 / 3, 2 / 3])
terc = np.digitize(env, edges)
rows = []
for name, lo, hi in [("low", 0, edges[0]), ("middle", edges[0], edges[1]), ("high", edges[1], np.inf)]:
    mask = sel & (terc == (0 if name == "low" else 1 if name == "middle" else 2))
    e = env[mask]
    idx_true = kt[mask]
    idx_s = (S[:, :, j][:, mask] / e[None, :])
    idx_m = (M[:, :, j][:, mask] / e[None, :])
    r_s = float(np.sqrt(np.mean((idx_s - idx_true[None, :]) ** 2)))
    r_m = float(np.sqrt(np.mean((idx_m - idx_true[None, :]) ** 2)))
    mw_s = float(np.sqrt(np.mean((S[:, :, j][:, mask] - ypv[mask][None, :]) ** 2)))
    mw_m = float(np.sqrt(np.mean((M[:, :, j][:, mask] - ypv[mask][None, :]) ** 2)))
    rows.append(dict(tercile=name, hours=int(mask.sum()), envelope_lo=float(lo), envelope_hi=float(hi),
                     index_rmse_single=r_s, index_rmse_multi=r_m, index_gain=r_m - r_s,
                     mw_rmse_single=mw_s, mw_rmse_multi=mw_m, mw_gain=mw_m - mw_s))
R = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("daylight hours (envelope >= 100 MW):", int(daylight.sum()), " hours with envelope > 500 MW:", int(sel.sum()))
print(R.round(3).to_string(index=False))
# whole-block and daylight index gains, for the sentence that quotes them
for label, mask in [("block", np.ones(len(env), bool)), ("daylight", daylight)]:
    e = env[mask]
    r_s = float(np.sqrt(np.mean((S[:, :, j][:, mask] / e[None, :] - kt[mask][None, :]) ** 2)))
    r_m = float(np.sqrt(np.mean((M[:, :, j][:, mask] / e[None, :] - kt[mask][None, :]) ** 2)))
    print(f"index RMSE {label}: single {r_s:.3f} multi {r_m:.3f} gain {r_m - r_s:+.3f}")
R.to_csv(f"{G}/results/tercile_decomposition.csv", index=False)
print("wrote results/tercile_decomposition.csv")
