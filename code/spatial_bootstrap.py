"""Paired intervals for the spatial-wind RMSE differences: seeds x moving blocks of time.

For each design (union, single) and each spatial variant the paired difference in squared error
against the centroid arm is formed per seed and test hour, then resampled (a) over seeds,
(b) over circular moving blocks of the test period, and (c) over both at once, with the same
convention as code/bootstrap_2d.py for the multi-task comparison. The ridge arms are a single
deterministic fit, so their seed dimension is empty and only the time interval is defined.

Inputs are the prediction files written by code/spatial_wind.py and code/spatial_wind_nn.py.
"""
import os, sys
import numpy as np, pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
BLOCK = int(sys.argv[2]) if len(sys.argv) > 2 else 168
rng = np.random.default_rng(20261227)

ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
rows = []
for design in ["union", "single"]:
    for learner in ["ridge", "nn"]:
        path = f"{G}/results/spatial_preds_{learner}_{design}.npz"
        if not os.path.exists(path):
            print("missing", path, flush=True)
            continue
        z = np.load(path)
        y = z["ytrue"]
        P = {k: z[k] for k in z.files if k != "ytrue"}
        if P["centroid"].ndim == 1:
            P = {k: v[None, :] for k, v in P.items()}
        nseed, nhours = P["centroid"].shape
        nblocks = int(np.ceil(nhours / BLOCK))

        def draw_blocks():
            starts = rng.integers(0, nhours, size=nblocks)
            idx = (starts[:, None] + np.arange(BLOCK)[None, :]).ravel() % nhours
            return idx[:nhours]

        for variant in ["fivepoint", "weighted"]:
            d = (y[None, :] - P[variant]) ** 2 - (y[None, :] - P["centroid"]) ** 2
            obs = float(d.mean())
            rmse_obs = float(np.sqrt(((y[None, :] - P[variant]) ** 2).mean())
                             - np.sqrt(((y[None, :] - P["centroid"]) ** 2).mean()))
            se_v = (y[None, :] - P[variant]) ** 2
            se_c = (y[None, :] - P["centroid"]) ** 2

            def rmse_gap(rows_sel, idx):
                return float(np.sqrt(se_v[rows_sel][:, idx].mean())
                             - np.sqrt(se_c[rows_sel][:, idx].mean()))
            allrows = np.arange(nseed)
            if nseed > 1:
                b_seed = np.array([d[rng.integers(0, nseed, size=nseed)].mean() for _ in range(B)])
                r_seed = np.array([rmse_gap(rng.integers(0, nseed, size=nseed), np.arange(nhours)) for _ in range(B)])
            else:
                b_seed = np.array([obs])
                r_seed = np.array([rmse_obs])
            b_time = np.empty(B); b_both = np.empty(B); r_time = np.empty(B); r_both = np.empty(B)
            for b in range(B):
                idx = draw_blocks()
                b_time[b] = d[:, idx].mean()
                r_time[b] = rmse_gap(allrows, idx)
                sd = rng.integers(0, nseed, size=nseed)
                b_both[b] = d[sd][:, idx].mean()
                r_both[b] = rmse_gap(sd, idx)
            rows.append(dict(design=design, learner=learner, variant=variant, nseed=nseed, nhours=nhours,
                             mse_diff=obs, rmse_diff=rmse_obs,
                             seed_lo=ci(b_seed)[0], seed_hi=ci(b_seed)[1],
                             time_lo=ci(b_time)[0], time_hi=ci(b_time)[1],
                             both_lo=ci(b_both)[0], both_hi=ci(b_both)[1],
                             rseed_lo=ci(r_seed)[0], rseed_hi=ci(r_seed)[1],
                             rtime_lo=ci(r_time)[0], rtime_hi=ci(r_time)[1],
                             rboth_lo=ci(r_both)[0], rboth_hi=ci(r_both)[1],
                             var_seed=float(b_seed.var()), var_time=float(b_time.var()),
                             var_both=float(b_both.var())))
            print("done", design, learner, variant, flush=True)
out = pd.DataFrame(rows)
out.to_csv(f"{G}/results/spatial_bootstrap.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(1).to_string(index=False))
