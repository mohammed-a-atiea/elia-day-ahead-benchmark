"""Shared-trunk MLP in numpy: identical architecture for single-task (one head)
and multi-task (three heads), so the only difference is weight sharing."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, CODE, result, figure)
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

exec(open(os.path.join(CODE, "run_multitask.py")).read().split("out_rows = []")[0])

H1, H2, EPOCHS, LR, BATCH = 32, 16, 40, 3e-3, 256


def train_mlp(Xtr, Ytr, Xva, Yva, seed=42):
    rng = np.random.default_rng(seed)
    n, d = Xtr.shape
    k = Ytr.shape[1]
    W1 = rng.normal(0, 1 / np.sqrt(d), (d, H1)); b1 = np.zeros(H1)
    W2 = rng.normal(0, 1 / np.sqrt(H1), (H1, H2)); b2 = np.zeros(H2)
    W3 = rng.normal(0, 1 / np.sqrt(H2), (H2, k)); b3 = np.zeros(k)
    params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    t = 0
    best = (np.inf, None)
    for ep in range(EPOCHS):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = idx[s:s + BATCH]
            x, y = Xtr[b], Ytr[b]
            z1 = x @ W1 + b1; a1 = np.tanh(z1)
            z2 = a1 @ W2 + b2; a2 = np.tanh(z2)
            out = a2 @ W3 + b3
            err = out - y
            g3 = 2 * err / err.size
            gW3 = a2.T @ g3; gb3 = g3.sum(0)
            g2 = (g3 @ W3.T) * (1 - a2 ** 2)
            gW2 = a1.T @ g2; gb2 = g2.sum(0)
            g1 = (g2 @ W2.T) * (1 - a1 ** 2)
            gW1 = x.T @ g1; gb1 = g1.sum(0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                mh = m[i] / (1 - 0.9 ** t); vh = v[i] / (1 - 0.999 ** t)
                p -= LR * mh / (np.sqrt(vh) + 1e-8)
        # validation loss
        z1 = Xva @ W1 + b1; a1 = np.tanh(z1)
        z2 = a1 @ W2 + b2; a2 = np.tanh(z2)
        vl = float(np.mean((a2 @ W3 + b3 - Yva) ** 2))
        if vl < best[0]:
            best = (vl, [p.copy() for p in params])
    W1, b1, W2, b2, W3, b3 = best[1]
    return lambda X: np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3


rows = []
for tag, smap in [("raw", series_raw), ("physics", series_phys)]:
    f = union_features(smap).dropna()
    f = f[~f.index.isin(imputed)]
    y = pd.DataFrame({k: smap[k].reindex(f.index).values for k in smap}, index=f.index)
    sm = split_mask(f.index)
    tr, va, te = sm["train"], sm["val"], sm["test"]
    xs = StandardScaler().fit(f[tr].values)
    Xtr, Xva, Xte = xs.transform(f[tr].values), xs.transform(f[va].values), xs.transform(f[te].values)
    ys = StandardScaler().fit(y[tr].values)
    Ytr, Yva = ys.transform(y[tr].values), ys.transform(y[va].values)
    idx_te = f.index[te]

    # single-task controls, same architecture and schedule
    single = {}
    for j, k in enumerate(smap):
        net = train_mlp(Xtr, Ytr[:, [j]], Xva, Yva[:, [j]])
        pred = BACK[tag][k](net(Xte)[:, 0] * ys.scale_[j] + ys.mean_[j], idx_te)
        single[k] = pred
    # multi-task: one trunk, three heads trained jointly
    mt = train_mlp(Xtr, Ytr, Xva, Yva)
    P = ys.inverse_transform(mt(Xte))

    for j, k in enumerate(smap):
        yt = true_mw[k].reindex(idx_te).values
        pm = BACK[tag][k](P[:, j], idx_te)
        for label, pred in [("single-task", single[k]), ("multi-task", pm)]:
            rows.append({"rep": tag, "model": label, "target": k,
                         "RMSE_MW": round(mean_squared_error(yt, pred) ** 0.5, 1),
                         "MAE_MW": round(mean_absolute_error(yt, pred), 1),
                         "R2": round(r2_score(yt, pred), 4),
                         "rmse": mean_squared_error(yt, pred) ** 0.5})
    print("done", tag, flush=True)

res = pd.DataFrame(rows)
res["skill_vs_single"] = np.nan
for tag in res.rep.unique():
    for k in res.target.unique():
        b = res[(res.rep == tag) & (res.target == k) & (res.model == "single-task")].rmse.iloc[0]
        sel = (res.rep == tag) & (res.target == k)
        res.loc[sel, "skill_vs_single"] = 1 - res.loc[sel, "rmse"] / b
print(res.drop(columns=["rmse"]).to_string(index=False))
res.to_csv(os.path.join(RESULTS, "multitask_np.csv"), index=False)
