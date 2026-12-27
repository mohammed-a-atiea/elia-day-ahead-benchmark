"""Reconcile the tilt-sensitivity ridge numbers of Section 5.2.1 with the clear-sky ridge number of Table 5.

Writes results/pv_ceiling_reconciliation.csv.  The two published numbers differ in the ceiling
(single plane versus the best of four orientations at each hour) and in the scoring mask
(ceiling >= 100 MW versus >= 1 MW); this script isolates each.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ALIGNED, DATASET_REPORT, RESULTS
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True); df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT)); imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))
SPL = {"train": ("2020-10-09", "2024-09-30 23:59:59"), "val": ("2024-10-01", "2025-09-30 23:59:59"),
       "test": ("2025-10-01", "2026-10-25 23:59:59")}

def features(y):
    s = y.shift(24); f = pd.DataFrame(index=y.index)
    f["hour_sin"]=np.sin(2*np.pi*df["hour_local"]/24); f["hour_cos"]=np.cos(2*np.pi*df["hour_local"]/24)
    f["dow_sin"]=np.sin(2*np.pi*df["dow_local"]/7); f["dow_cos"]=np.cos(2*np.pi*df["dow_local"]/7)
    f["doy_sin"]=np.sin(2*np.pi*df["doy"]/365.25); f["doy_cos"]=np.cos(2*np.pi*df["doy"]/365.25)
    for lag in [24,25,26,48,72,168]: f[f"lag{lag}"]=y.shift(lag)
    for nm in ("mean","std","max","min"): f[f"roll24_{nm}"]=getattr(s.rolling(24),nm)()
    f["roll168_mean"]=s.rolling(168).mean(); f["target"]=y
    return f

def run(poa_col, mask_mw):
    ceil = (df["cap_pv_mw"]*df[poa_col]/1000.0).values
    day = ceil >= mask_mw
    kt = pd.Series(0.0, index=df.index); kt[day] = (df["pv_mw"][day]/ceil[day]).clip(0.0,1.2)
    f = features(kt).dropna(); f = f[~f.index.isin(imputed)]
    feats=[c for c in f.columns if c!="target"]
    tr=f[(f.index>=pd.Timestamp(SPL["train"][0],tz="UTC"))&(f.index<=pd.Timestamp(SPL["train"][1],tz="UTC"))]
    va=f[(f.index>=pd.Timestamp(SPL["val"][0],tz="UTC"))&(f.index<=pd.Timestamp(SPL["val"][1],tz="UTC"))]
    te=f[(f.index>=pd.Timestamp(SPL["test"][0],tz="UTC"))&(f.index<=pd.Timestamp(SPL["test"][1],tz="UTC"))]
    best=None
    for a in [0.01,0.1,1.0,10.0,100.0,1000.0]:
        r=make_pipeline(StandardScaler(),Ridge(alpha=a)); r.fit(tr[feats].values,tr["target"].values)
        e=mean_squared_error(va["target"].values,r.predict(va[feats].values))**0.5
        if best is None or e<best[0]: best=(e,a,r)
    khat=np.clip(best[2].predict(te[feats].values),0,1.2)
    idx=te.index; c=ceil[df.index.get_indexer(idx)]; ytrue=df["pv_mw"].loc[idx].values
    pred=np.maximum(khat*c,0.0); m=(c>=mask_mw)
    return float(np.sqrt(np.mean((ytrue[m]-pred[m])**2))), best[1], int(m.sum())

rows=[]
for col,mask in [("poa_clear_hourly_wm2",100.0),("poa_clear_max_hourly_wm2",100.0),("poa_clear_max_hourly_wm2",1.0),("poa_clear_hourly_wm2",1.0)]:
    r,a,n=run(col,mask)
    rows.append(dict(ceiling=col, mask_mw=mask, ridge_rmse_mw=round(r,1), ridge_alpha=a, scored_hours=n))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "pv_ceiling_reconciliation.csv"), index=False)
