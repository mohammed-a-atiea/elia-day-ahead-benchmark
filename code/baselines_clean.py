"""Clean single-target baselines at the gate-closure origin.

Two schemes: long window without weather (2020-10-09..2024-09-30) and short window with and without
weather (2024-03-15..2024-09-30, the span the named ECMWF archive covers). MLP budget max_iter=2000
with early stopping and best-epoch retention. Usage: python baselines_clean.py <target|all>
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.compose import TransformedTargetRegressor

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
ONLY = sys.argv[1] if len(sys.argv) > 1 else "all"
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
def block(k):
    return [f"{k}_{s}" for s in ["L0", "L1", "L2", "L24", "L48", "L168",
                                 "r24mean", "r24std", "r24max", "r24min", "r168mean"]]
VAL = ("2024-10-01", "2025-09-30")
TEST = ("2025-10-01", "2026-10-25")
def mask(a, b):
    return ((F.delivery_day >= a) & (F.delivery_day <= b)).values
te0 = mask(*TEST)
SCHEMES = {"long": {"train": ("2020-10-09", "2024-09-30"), "rows": np.ones(len(F), bool)},
           "short": {"train": ("2024-03-15", "2024-09-30"), "rows": F.nwp_ok.values}}
rows, store = [], []
for sch, d in SCHEMES.items():
    tr = mask(*d["train"]) & d["rows"]; va = mask(*VAL) & d["rows"]; te = mask(*TEST) & d["rows"]
    for tgt in ["load", "wind", "pv"]:
        if ONLY != "all" and tgt != ONLY:
            continue
        y = F[f"y_{tgt}"].values
        for wx, tag in [(False, "nowx"), (True, "nwp")]:
            if wx and sch == "long":
                continue
            X = F[CAL + block(tgt) + (NWP if wx else [])].values
            best = None
            for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
                r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(X[tr], y[tr])
                e = mean_squared_error(y[va], r.predict(X[va])) ** 0.5
                if best is None or e < best[0]:
                    best = (e, a, r)
            pr = best[2].predict(X[te])
            m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                alpha=1e-4, learning_rate_init=1e-3, max_iter=2000, early_stopping=True,
                n_iter_no_change=15, validation_fraction=0.1, shuffle=False, random_state=42))
            m.fit(X[tr], y[tr])
            pm = m.predict(X[te])
            print("fit %-5s %-4s %-4s n_iter %4d val %7.1f test %7.1f" % (sch, tgt, tag,
                  m.named_steps["mlpregressor"].n_iter_,
                  mean_squared_error(y[va], m.predict(X[va])) ** 0.5,
                  mean_squared_error(y[te], pm) ** 0.5), flush=True)
            for nm, p in [(f"Ridge_{tag}", pr), (f"MLP_{tag}", pm)]:
                store.append((sch, nm, tgt, p))
                rows.append(dict(scheme=sch, target=tgt, model=nm, n_train=int(tr.sum()),
                                 n_iter=int(m.named_steps["mlpregressor"].n_iter_) if nm.startswith("MLP") else 0,
                                 RMSE=mean_squared_error(y[te], p) ** 0.5,
                                 MAE=mean_absolute_error(y[te], p), R2=r2_score(y[te], p),
                                 bias=float(np.mean(p - y[te]))))
R = pd.DataFrame(rows)
for (sch, tgt), g in R.groupby(["scheme", "target"]):
    b = float(g.loc[g.model == "Persistence_old", "RMSE"].iloc[0]) if (g.model == "Persistence_old").any() else np.nan
    R.loc[g.index, "skill_vs_persistence_old"] = 1 - g.RMSE / b if np.isfinite(b) else np.nan
pd.set_option("display.width", 200)
print(R.round(2).to_string(index=False))
R.to_csv(f"{G}/results/baselines_clean_{ONLY}.csv", index=False)
P = F.loc[te0, ["ts", "delivery_day", "y_load", "y_wind", "y_pv", "y_net"]].copy()
for sch, nm, tgt, p in store:
    P[f"{sch}|{nm}|{tgt}"] = p
for nm, col in [("Persistence_old", "p_old_"), ("Persistence_new", "p_new_")]:
    for tgt in ["load", "wind", "pv"]:
        P[f"any|{nm}|{tgt}"] = F.loc[te0, col + tgt].values
P.to_csv(f"{G}/results/preds_clean_{ONLY}.csv", index=False)
print("saved", ONLY, R.shape, P.shape)
