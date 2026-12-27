import os
"""Two-dimensional bootstrap for the multi-task effect: seeds x moving blocks of time.

For each set and target the paired difference in squared error between the multi-task and the
single-task net is formed per seed and hour, then resampled (a) over seeds, (b) over circular moving
blocks of the test period, and (c) over both at once. Reporting the three intervals separates the
initialisation uncertainty from the temporal sampling uncertainty.
"""
import glob, os, sys
import numpy as np, pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
_F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
_mt = ((_F.delivery_day >= "2025-10-01") & (_F.delivery_day <= "2026-10-25")).values
YMW = np.column_stack([_F.y_load.values, _F.y_wind.values, _F.y_pv.values])[_mt]
PRED = f"{G}/results/mt_preds"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
BLOCK = int(sys.argv[2]) if len(sys.argv) > 2 else 168
rng = np.random.default_rng(20261227)


rows = []
D = {}
for st in ["raw", "raw_nwp", "phys", "phys_nwp"]:
    files = sorted(glob.glob(f"{PRED}/{st}_[0-9]*.npz"))
    if len(files) < 10:
        print("skip", st, len(files)); continue
    S = np.stack([np.load(f)["single"] for f in files])   # seeds x hours x 3, megawatts
    P = np.stack([np.load(f)["multi"] for f in files])
    Y = YMW  # realised megawatts for every set (stored ytrue is in training-target units)
    nseed, nhours, ntar = S.shape
    targets = ["load", "wind", "pv"]
    for j, tgt in enumerate(targets):
        d = (Y[:, j] - P[:, :, j]) ** 2 - (Y[:, j] - S[:, :, j]) ** 2   # seeds x hours, paired
        if tgt == "pv":
            D[st] = d
        obs = d.mean()
        rmse_obs = np.sqrt(((Y[:, j] - P[:, :, j]) ** 2).mean(0)).mean() - np.sqrt(((Y[:, j] - S[:, :, j]) ** 2).mean(0)).mean()
        nblocks = int(np.ceil(nhours / BLOCK))
        def draw_blocks():
            starts = rng.integers(0, nhours, size=nblocks)
            idx = (starts[:, None] + np.arange(BLOCK)[None, :]).ravel() % nhours
            return idx[:nhours]
        # seed only
        b_seed = np.empty(B); b_time = np.empty(B); b_both = np.empty(B)
        for b in range(B):
            sd = rng.integers(0, nseed, size=nseed)
            b_seed[b] = d[sd].mean()
        for b in range(B):
            idx = draw_blocks()
            b_time[b] = d[:, idx].mean()
        for b in range(B):
            sd = rng.integers(0, nseed, size=nseed)
            idx = draw_blocks()
            b_both[b] = d[sd][:, idx].mean()
        ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
        rows.append(dict(set=st, target=tgt, mse_diff=obs, rmse_diff=rmse_obs,
                         seed_lo=ci(b_seed)[0], seed_hi=ci(b_seed)[1],
                         time_lo=ci(b_time)[0], time_hi=ci(b_time)[1],
                         both_lo=ci(b_both)[0], both_hi=ci(b_both)[1],
                         var_seed=float(b_seed.var()), var_time=float(b_time.var()),
                         var_both=float(b_both.var())))
        print("done", st, tgt, flush=True)
# The interaction between the two representations on the photovoltaic target: the per-seed paired
# difference in squared error (multi minus single) in the physics representation less the same
# quantity in the raw one.
irows = []
for pa, pb in [("phys", "raw"), ("phys_nwp", "raw_nwp")]:
    if pa not in D or pb not in D:
        continue
    di = D[pa] - D[pb]
    nh_i, ns_i = di.shape[1], di.shape[0]
    nb_i = int(np.ceil(nh_i / BLOCK))
    bi_both = np.empty(B); bi_seed = np.empty(B)
    for b in range(B):
        sd = rng.integers(0, ns_i, size=ns_i)
        bi_seed[b] = di[sd].mean()
        starts = rng.integers(0, nh_i, size=nb_i)
        idx = (starts[:, None] + np.arange(BLOCK)[None, :]).ravel() % nh_i
        bi_both[b] = di[sd][:, idx[:nh_i]].mean()
    qi = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    neg = int((di.mean(axis=1) < 0).sum())
    irows.append(dict(pair=f"{pa} minus {pb}", interaction_mse=float(di.mean()),
                      both_lo=qi(bi_both)[0], both_hi=qi(bi_both)[1],
                      seed_lo=qi(bi_seed)[0], seed_hi=qi(bi_seed)[1], seeds_negative=neg,
                      seeds=int(ns_i), block=int(BLOCK), draws=int(B)))
    print("interaction %s minus %s: %.1f  both %s  seed %s  negative in %d of %d" % (
        pa, pb, di.mean(), qi(bi_both), qi(bi_seed), neg, ns_i))
# One write, replacing whatever was there: the file is a function of this run and nothing else, so
# two consecutive runs give byte-identical output.
if irows:
    pd.DataFrame(irows).to_csv(f"{G}/results/mt_interaction_block{BLOCK}.csv", index=False)
R = pd.DataFrame(rows)
R["seed_share"] = R.var_seed / (R.var_seed + R.var_time)
pd.set_option("display.width", 250)
print(R.round(4).to_string(index=False))
R.to_csv(f"{G}/results/mt_bootstrap_2d_block{BLOCK}.csv", index=False)
