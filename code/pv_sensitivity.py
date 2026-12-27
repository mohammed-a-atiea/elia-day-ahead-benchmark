"""PV physical sensitivity: tilt/azimuth, module temperature, clipping, direct irradiance."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

lat, lon = 50.5, 4.5
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))
SPL = {"train": ("2020-10-09", "2024-09-30 23:59:59"), "val": ("2024-10-01", "2025-09-30 23:59:59"),
       "test": ("2025-10-01", "2026-10-25 23:59:59")}

def clearsky(idx):
    utc = idx.tz_convert("UTC"); doy = utc.dayofyear.values
    frac = (utc.hour.values + utc.minute.values/60.0)/24.0
    gamma = 2*np.pi/365.0*(doy-1+(frac-0.5))
    eqtime = 229.18*(0.000075+0.001868*np.cos(gamma)-0.032077*np.sin(gamma)
                     -0.014615*np.cos(2*gamma)-0.040849*np.sin(2*gamma))
    decl = (0.006918-0.399912*np.cos(gamma)+0.070257*np.sin(gamma)-0.006758*np.cos(2*gamma)
            +0.000907*np.sin(2*gamma)-0.002697*np.cos(3*gamma)+0.00148*np.sin(3*gamma))
    tst = (utc.hour.values*60+utc.minute.values)+eqtime+4*lon
    ha = np.deg2rad(tst/4.0-180.0)
    cz = np.clip(np.sin(np.deg2rad(lat))*np.sin(decl)+np.cos(np.deg2rad(lat))*np.cos(decl)*np.cos(ha),-1,1)
    g = np.where(cz>0.01, 1098.0*cz*np.exp(-0.057/np.maximum(cz,1e-6)), 0.0)
    return cz, g, decl, ha

def poa_tilt(idx, tilt_deg, az_deg):
    cz, g, decl, ha = clearsky(idx)
    zen = np.arccos(np.clip(cz,-1,1))
    num = np.sin(decl)-np.sin(np.deg2rad(lat))*np.cos(zen)
    den = np.cos(np.deg2rad(lat))*np.maximum(np.sin(zen),1e-6)
    az = np.arccos(np.clip(num/np.maximum(den,1e-9),-1,1))
    az = np.where(ha>0, 2*np.pi-az, az)
    kt = np.clip(np.where(cz>0.01, g/np.maximum(1367.0*cz,1e-6), 0.0),0,1)
    kd = np.where(kt<=0.22, 1.0-0.09*kt,
         np.where(kt<=0.80, 0.9511-0.1604*kt+4.388*kt**2-16.638*kt**3+12.336*kt**4, 0.165))
    dhi = np.where(cz>0.01, kd*g, 0.0); dni = np.where(cz>0.01,(g-dhi)/np.maximum(cz,1e-6),0.0)
    tilt = np.deg2rad(tilt_deg); paz = np.deg2rad(az_deg)
    cos_aoi = np.cos(zen)*np.cos(tilt)+np.sin(zen)*np.sin(tilt)*np.cos(az-paz)
    return np.maximum(dni*np.maximum(cos_aoi,0.0)+dhi*(1+np.cos(tilt))/2+g*0.2*(1-np.cos(tilt))/2,0.0)

fine = pd.date_range(df.index.min(), df.index.max()+pd.Timedelta(minutes=45), freq="15min", tz="UTC")

def hourly_poa(tilt, az):
    v = pd.Series(poa_tilt(fine, tilt, az), index=fine).resample("h").mean().reindex(df.index)
    return v.fillna(0.0).values

def features(y):
    s = y.shift(24); f = pd.DataFrame(index=y.index)
    f["hour_sin"]=np.sin(2*np.pi*df["hour_local"]/24); f["hour_cos"]=np.cos(2*np.pi*df["hour_local"]/24)
    f["dow_sin"]=np.sin(2*np.pi*df["dow_local"]/7); f["dow_cos"]=np.cos(2*np.pi*df["dow_local"]/7)
    f["doy_sin"]=np.sin(2*np.pi*df["doy"]/365.25); f["doy_cos"]=np.cos(2*np.pi*df["doy"]/365.25)
    for lag in [24,25,26,48,72,168]: f[f"lag{lag}"]=y.shift(lag)
    for nm in ("mean","std","max","min"): f[f"roll24_{nm}"]=getattr(s.rolling(24),nm)()
    f["roll168_mean"]=s.rolling(168).mean(); f["target"]=y
    return f

def run(tilt, az):
    P = hourly_poa(tilt, az)
    ceil = df["cap_pv_mw"].values*P/1000.0
    day = ceil >= 100.0
    kt = pd.Series(0.0, index=df.index)
    kt[day] = (df["pv_mw"][day]/ceil[day]).clip(0.0,1.2)
    f = features(kt).dropna(); f = f[~f.index.isin(imputed)]
    feats=[c for c in f.columns if c!="target"]
    tr=f[(f.index>=pd.Timestamp(SPL["train"][0],tz="UTC"))&(f.index<=pd.Timestamp(SPL["train"][1],tz="UTC"))]
    va=f[(f.index>=pd.Timestamp(SPL["val"][0],tz="UTC"))&(f.index<=pd.Timestamp(SPL["val"][1],tz="UTC"))]
    te=f[(f.index>=pd.Timestamp(SPL["test"][0],tz="UTC"))&(f.index<=pd.Timestamp(SPL["test"][1],tz="UTC"))]
    res={}
    best=None
    for a in [0.01,0.1,1.0,10.0,100.0,1000.0]:
        r=make_pipeline(StandardScaler(),Ridge(alpha=a)); r.fit(tr[feats].values,tr["target"].values)
        e=mean_squared_error(va["target"].values,r.predict(va[feats].values))**0.5
        if best is None or e<best[0]: best=(e,a,r)
    for nm,mdl in [("Ridge",best[2]),("MLP",make_pipeline(StandardScaler(),MLPRegressor(
            hidden_layer_sizes=(64,32),alpha=1e-4,learning_rate_init=1e-3,max_iter=250,
            early_stopping=True,n_iter_no_change=12,validation_fraction=0.1,shuffle=False,random_state=42)))]:
        if nm=="MLP": mdl.fit(tr[feats].values,tr["target"].values)
        khat=np.clip(mdl.predict(te[feats].values),0,1.2)
        idx=te.index; c=ceil[df.index.get_indexer(idx)]; ytrue=df["pv_mw"].loc[idx].values
        pred=np.maximum(khat*c,0.0)
        m=(c>=100.0)
        res[nm]=dict(rmse_mw=float(np.sqrt(np.mean((ytrue[m]-pred[m])**2))),
                     rmse_kt=float(np.sqrt(np.mean((te["target"].values[m]-khat[m])**2))))
    return res

rows=[]
for tilt,az,tag in [(20,180,"20 deg, south"),(35,180,"35 deg, south (base)"),(50,180,"50 deg, south"),
                    (35,90,"35 deg, east"),(35,270,"35 deg, west")]:
    r=run(tilt,az)
    rows.append(dict(variant=tag, ridge_rmse_mw=round(r["Ridge"]["rmse_mw"],1),
                     mlp_rmse_mw=round(r["MLP"]["rmse_mw"],1),
                     ridge_rmse_kt=round(r["Ridge"]["rmse_kt"],4)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "pv_tilt_sensitivity.csv"),index=False)
