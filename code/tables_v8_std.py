import os
"""Tables 4 and 7 under the single preprocessing rule: inputs and targets
standardised on the training block, three seeds for the neural network.

Ridge is fitted on the standardised target as well; because the penalty is
selected on the validation block from a fixed grid, this reproduces the raw-target
fit exactly (checked: same alpha, same RMSE to two decimals).
"""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
OUT = f"{G}/manuscript/tables"
os.makedirs(OUT, exist_ok=True)
F = pd.read_csv(f"{G}/data/features.csv.gz", parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
A = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0,
                parse_dates=True)
A.index = pd.to_datetime(A.index, utc=True)
ACT = {"load": A.load_mw, "wind": A.wind_mw, "pv": A.pv_mw}
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
NWP = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m",
       "shortwave_radiation", "cloud_cover", "relative_humidity_2m", "surface_pressure",
       "boundary_layer_height", "u100", "v100", "shear"]
def block(k):
    return [f"{k}_{s}" for s in ["L0", "L1", "L2", "L24", "L48", "L168",
                                 "r24mean", "r24std", "r24max", "r24min", "r168mean"]]
def mask(a, b):
    return ((F.delivery_day >= a) & (F.delivery_day <= b)).values
VAL, TEST = ("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-10-25")
SCH = {"long_nowx": (("2020-10-09", "2024-09-30"), np.ones(len(F), bool), False),
       "short_nowx": (("2024-03-15", "2024-09-30"), F.nwp_ok.values, False),
       "short_nwp": (("2024-03-15", "2024-09-30"), F.nwp_ok.values, True)}

res = {}
for tgt in ["load", "wind", "pv"]:
    y = F[f"y_{tgt}"].values
    mlp = pd.read_csv(f"{G}/results/mlp_std_{tgt}.csv").groupby("scheme").mean(numeric_only=True)
    for sch, (train, rws, wx) in SCH.items():
        tr = mask(*train) & rws; va = mask(*VAL) & rws; te = mask(*TEST) & rws
        X = F[CAL + block(tgt) + (NWP if wx else [])].values
        mu, sg = y[tr].mean(), y[tr].std()
        yz = (y - mu) / sg
        best = None
        for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            r = make_pipeline(StandardScaler(), Ridge(alpha=a)); r.fit(X[tr], yz[tr])
            e = mean_squared_error(yz[va], r.predict(X[va])) ** 0.5
            if best is None or e < best[0]:
                best = (e, a, r)
        p = best[2].predict(X[te]) * sg + mu
        res[(tgt, sch, "Ridge")] = dict(RMSE=mean_squared_error(y[te], p) ** 0.5,
                                       MAE=mean_absolute_error(y[te], p), R2=r2_score(y[te], p))
        res[(tgt, sch, "MLP")] = dict(RMSE=float(mlp.loc[sch, "RMSE"]), MAE=float(mlp.loc[sch, "MAE"]),
                                      R2=float(mlp.loc[sch, "R2"]))
        if sch == "long_nowx":
            g = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                              early_stopping=True, validation_fraction=0.1, random_state=42)
            g.fit(X[tr], yz[tr]); pg = g.predict(X[te]) * sg + mu
            res[(tgt, sch, "GB")] = dict(RMSE=mean_squared_error(y[te], pg) ** 0.5,
                                         MAE=mean_absolute_error(y[te], pg), R2=r2_score(y[te], pg))
    s = ACT[tgt]; s = s[~s.index.duplicated()]
    p24 = s.reindex(F.ts - pd.Timedelta(hours=24)).values
    p168 = s.reindex(F.ts - pd.Timedelta(hours=168)).values
    te = mask(*TEST)
    for nm, pp in [("Persistence", p24), ("Seasonal naive", p168)]:
        res[(tgt, "long_nowx", nm)] = dict(RMSE=mean_squared_error(y[te], pp[te]) ** 0.5,
                                          MAE=mean_absolute_error(y[te], pp[te]), R2=r2_score(y[te], pp[te]))

R = pd.DataFrame([dict(target=k[0], scheme=k[1], model=k[2], **v) for k, v in res.items()])
R.to_csv(f"{G}/results/baselines_v8_std.csv", index=False)
print(R.pivot_table(index=["target", "model"], columns="scheme", values="RMSE").round(1).to_string())

# ---- Table 4: long window, five baselines
lab = {"Persistence": "Persistence (24 h)", "Seasonal naive": "Seasonal naive (168 h)",
       "Ridge": "Ridge", "MLP": "MLP (64-32)", "GB": "Gradient boosting"}
base = R[R.scheme == "long_nowx"].set_index(["target", "model"])
rows = []
for t in ["load", "wind", "pv"]:
    pers = base.loc[(t, "Persistence"), "RMSE"]
    for m in ["Persistence", "Seasonal naive", "Ridge", "MLP", "GB"]:
        r = base.loc[(t, m)]
        rows.append(({"load":"Load","wind":"Wind","pv":"PV"}[t], lab[m], f"{r.RMSE:,.1f}", f"{r.MAE:,.1f}",
                     f"{r.R2:.3f}", f"{100*(1-r.RMSE/pers):.1f}\\%"))
tex = ["% generated by code/tables_v8_std.py from results/baselines_v8_std.csv at the gate-closure origin",
       "\\begin{tabular}{p{1.0cm}>{\\raggedright\\arraybackslash}p{3.9cm}rrrR{2.3cm}}", "\\hline",
       "\\textbf{Target} & \\textbf{Model} & \\textbf{RMSE (MW)} & \\textbf{MAE (MW)} & \\textbf{$R^2$} & \\textbf{Skill vs persistence} \\\\",
       "\\hline"]
prev = None
for r in rows:
    if prev and r[0] != prev:
        tex.append("\\hline")
    tex.append(" & ".join(r) + " \\\\")
    prev = r[0]
tex += ["\\hline", "\\end{tabular}", ""]
open(f"{OUT}/tab4.tex", "w").write("\n".join(tex))

# ---- Table 7: three columns, three models per target
def cell(t, sch, m):
    r = R[(R.target == t) & (R.scheme == sch) & (R.model == m)].iloc[0]
    return f"{r.RMSE:,.1f} ({r.R2:.3f})"
rows = []
for t, tn in [("load", "Load"), ("wind", "Wind"), ("pv", "PV")]:
    pc = cell(t, "long_nowx", "Persistence")
    rows.append([tn, "Persistence", pc, pc, pc])
    for m, mn in [("Ridge", "Ridge"), ("MLP", "MLP")]:
        rows.append([tn, mn, cell(t, "long_nowx", m), cell(t, "short_nowx", m), cell(t, "short_nwp", m)])
    bc = pd.read_csv(f"{G}/results/boosting_components.csv").set_index("target").loc[t]
    rows.append([tn, "Boosting", "--", "--", f"{bc.rmse:,.1f} ({bc.r2:.3f})"])
tex = ["% generated by code/tables_v8_std.py from results/baselines_v8_std.csv; the three boosting cells come from results/boosting_components.csv, written by boosting_components.py",
       "\\begin{tabular}{p{0.9cm}p{2.1cm}>{\\raggedright\\arraybackslash}p{3.5cm}>{\\raggedright\\arraybackslash}p{3.5cm}>{\\raggedright\\arraybackslash}p{3.5cm}}",
       "\\hline",
       "\\textbf{Target} & \\textbf{Model} & \\textbf{1. Long window, no weather} & \\textbf{2. Short window, no weather} & \\textbf{3. Short window, day-1 forecast} \\\\",
       "\\hline"] + [" & ".join(r) + " \\\\" for r in rows] + ["\\hline", "\\end{tabular}", ""]
open(f"{OUT}/tab7.tex", "w").write("\n".join(tex))
print("\n".join(tex[5:]))
