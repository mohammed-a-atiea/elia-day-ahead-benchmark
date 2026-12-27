import os
"""Wind-inverse sensitivity: does the treatment of the zero-output hour change any result?

Modes:
  base_low    filter the imputed-load hour (as the paper does), zero output -> v = 0
  base_high   same filter, zero output -> v = 25 (cut-out branch)
  incl_low    do NOT filter, zero output -> v = 0
  incl_high   do NOT filter, zero output -> v = 25
  incl_drop   do NOT filter but drop the ambiguous hour from the wind fit
"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, CODE, result, figure)
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MODE = sys.argv[1]
H = 24
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))

SPLITS = {"train": ("2020-10-09", "2024-09-30 23:59:59"),
          "val": ("2024-10-01", "2025-09-30 23:59:59"),
          "test": ("2025-10-01", "2026-10-25 23:59:59")}

CAP_W = df["cap_wind_total_mw"]
p = (df["wind_mw"] / CAP_W).clip(0.0, None)


def curve(v):
    v = np.asarray(v, float)
    o = np.zeros_like(v)
    a = (v >= 3) & (v < 12)
    o[a] = (v[a] ** 3 - 27) / (1728 - 27)
    o[(v >= 12) & (v < 25)] = 1.0
    return o


def inv_curve(pp, zero_branch):
    pp = np.asarray(pp, float)
    out = np.zeros_like(pp)
    m = pp > 0
    out[m] = (pp[m] * 1701.0 + 27.0) ** (1.0 / 3.0)
    out[pp >= 1.0] = 12.0
    out[pp <= 0] = zero_branch
    return out


zero_branch = 25.0 if MODE.endswith("high") else 0.0
v_imp = pd.Series(inv_curve(p.values, zero_branch), index=df.index)
if MODE == "excl":
    # treat the ambiguous hour as missing rather than assigning it a branch
    v_imp[p <= 0] = np.nan


def build(y):
    d = pd.DataFrame({"y": y, "hour": df["hour_local"], "dow": df["dow_local"],
                      "doy": df["doy"]}, index=df.index)
    s = d["y"].shift(H)
    f = pd.DataFrame(index=d.index)
    f["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    f["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    f["dow_sin"] = np.sin(2 * np.pi * d["dow"] / 7)
    f["dow_cos"] = np.cos(2 * np.pi * d["dow"] / 7)
    f["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    for lag in [24, 25, 26, 48, 72, 168]:
        f[f"lag{lag}"] = d["y"].shift(lag)
    f["roll24_mean"] = s.rolling(24).mean()
    f["roll24_std"] = s.rolling(24).std()
    f["roll24_max"] = s.rolling(24).max()
    f["roll24_min"] = s.rolling(24).min()
    f["roll168_mean"] = s.rolling(168).mean()
    f["target"] = d["y"]
    return f


def split(f):
    out = {}
    for name, (a, b) in SPLITS.items():
        m = (f.index >= pd.Timestamp(a, tz="UTC")) & (f.index <= pd.Timestamp(b, tz="UTC"))
        out[name] = f[m]
    return out


f = build(v_imp).dropna()
if MODE.startswith("base"):
    f = f[~f.index.isin(imputed)]
if MODE == "incl_drop":
    f = f[f["target"] > 0]
parts = split(f)
feats = [c for c in f.columns if c != "target"]
Xtr, ytr = parts["train"][feats].values, parts["train"]["target"].values
Xva, yva = parts["val"][feats].values, parts["val"]["target"].values
Xte, yte_t = parts["test"][feats].values, parts["test"]["target"].values
idx = parts["test"].index
yte_mw = curve(np.clip(yte_t, 0, 40)) * CAP_W.reindex(idx).values

res = {}
pt = parts["test"]["lag24"].values
res["Persistence"] = mean_squared_error(yte_mw, curve(np.clip(pt, 0, 40)) * CAP_W.reindex(idx).values) ** 0.5
best = None
for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
    r = make_pipeline(StandardScaler(), Ridge(alpha=a))
    r.fit(Xtr, ytr)
    e = mean_squared_error(yva, r.predict(Xva)) ** 0.5
    if best is None or e < best[0]:
        best = (e, a, r)
res["Ridge"] = mean_squared_error(yte_mw, curve(np.clip(best[2].predict(Xte), 0, 40)) * CAP_W.reindex(idx).values) ** 0.5
mlp = make_pipeline(StandardScaler(),
                    MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-4,
                                 learning_rate_init=1e-3, max_iter=300,
                                 early_stopping=True, n_iter_no_change=15,
                                 validation_fraction=0.1, shuffle=False, random_state=int(os.environ.get("MLPSEED","42"))))
mlp.fit(Xtr, ytr)
res["MLP"] = mean_squared_error(yte_mw, curve(np.clip(mlp.predict(Xte), 0, 40)) * CAP_W.reindex(idx).values) ** 0.5
out = {k: round(float(v), 4) for k, v in res.items()}
out["mode"] = MODE
out["zero_branch"] = zero_branch
out["n_train"] = int(len(ytr))
out["n_train_rows"] = int(len(ytr))
out["ridge_alpha"] = best[1]
out["mlp_seed"] = int(os.environ.get("MLPSEED","42"))
print(json.dumps(out))
json.dump(out, open(result(f"wind_inv_{MODE}_s{os.environ.get('MLPSEED','42')}.json"), "w"), indent=1)
