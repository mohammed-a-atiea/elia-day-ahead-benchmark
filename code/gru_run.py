"""Recurrent control: one GRU layer over the 24 hours ending at the target hour."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json, sys, time
import numpy as np, pandas as pd
from gru_np import GRU

SET = sys.argv[1] if len(sys.argv) > 1 else "short_nwp"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
T = 24
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))
SPLITS = {"train": ("2024-02-01","2024-09-30 23:59:59"), "val": ("2024-10-01","2025-09-30 23:59:59"),
          "test": ("2025-10-01","2026-10-25 23:59:59")}
TARGETS = {"load_mw":"Load","wind_mw":"Wind","pv_mw":"PV"}

if SET == "short_nwp":
    h = json.load(open(NWP))["hourly"]
    W = pd.DataFrame({k:v for k,v in h.items() if k!="time"}, index=pd.to_datetime(h["time"],utc=True)).reindex(df.index)
    W = W.drop(columns=[c for c in W.columns if W[c].isna().all()])
    for c in W.columns: W[c]=W[c].interpolate(limit_direction="both")
    rad=np.deg2rad(W["wind_direction_100m_previous_day1"])
    W["u100"]=-W["wind_speed_100m_previous_day1"]*np.sin(rad); W["v100"]=-W["wind_speed_100m_previous_day1"]*np.cos(rad)
    W["shear"]=W["wind_speed_100m_previous_day1"]-W["wind_speed_10m_previous_day1"]
    WB=W[[c for c in W.columns if c.endswith("previous_day1")]+["u100","v100","shear"]].add_prefix("nwp_")
else:
    WB=pd.DataFrame(index=df.index)

def build(y):
    d=pd.DataFrame({"y":y,"hour":df["hour_local"],"dow":df["dow_local"],"doy":df["doy"]},index=df.index)
    s=d["y"].shift(24); f=pd.DataFrame(index=d.index)
    f["hour_sin"]=np.sin(2*np.pi*d["hour"]/24); f["hour_cos"]=np.cos(2*np.pi*d["hour"]/24)
    f["dow_sin"]=np.sin(2*np.pi*d["dow"]/7); f["dow_cos"]=np.cos(2*np.pi*d["dow"]/7)
    f["doy_sin"]=np.sin(2*np.pi*d["doy"]/365.25); f["doy_cos"]=np.cos(2*np.pi*d["doy"]/365.25)
    for lag in [24,25,26,48,72,168]: f[f"lag{lag}"]=d["y"].shift(lag)
    for nm in ("mean","std","max","min"): f[f"roll24_{nm}"]=getattr(s.rolling(24),nm)()
    f["roll168_mean"]=s.rolling(168).mean()
    f=f.join(WB); f["target"]=d["y"]
    f=f.dropna(); return f[~f.index.isin(imputed)]

out=[]
for col,lab in TARGETS.items():
    t0=time.time(); f=build(df[col].astype(float))
    feats=[c for c in f.columns if c!="target"]
    X=f[feats].values.astype(np.float64); y=f.target.values.astype(np.float64); ts=f.index
    seq=np.stack([X[i-T+1:i+1] for i in range(T-1,len(f))])       # (n,T,d)
    yt=y[T-1:]; tts=ts[T-1:]
    m={k:(tts>=pd.Timestamp(a,tz="UTC"))&(tts<=pd.Timestamp(b,tz="UTC")) for k,(a,b) in SPLITS.items()}
    mu=seq[m["train"]].mean((0,1)); sd=seq[m["train"]].std((0,1))+1e-9
    Z=(seq-mu)/sd; ym=yt[m["train"]].mean(); ys=yt[m["train"]].std()
    Ztr,Ytr=Z[m["train"]],((yt[m["train"]]-ym)/ys)[:,None]
    Zva,Yva=Z[m["val"]],((yt[m["val"]]-ym)/ys)[:,None]
    Zte=Z[m["test"]]
    rng=np.random.default_rng(SEED); net=GRU(Z.shape[2],32,rng)
    nparam=sum(v.size for v in net.p.values()); ttrain=0.0
    n=len(Ztr); bs=256; best=(np.inf,None); bad=0
    t0=time.time()
    for ep in range(40):
        idx=rng.permutation(n)
        for k in range(0,n,bs):
            b=idx[k:k+bs]; Xb=Ztr[b]; yb=Ytr[b]
            yp,cache=net.forward(Xb); dy=2*(yp-yb)/len(b)
            g=net.backward(Xb,dy,cache); net.step(g)
        pv=net.forward(Zva)[0][:,0]
        e=float(np.sqrt(np.mean(((pv*ys+ym)-yt[m["val"]])**2)))
        if e<best[0]: best=(e,{k:v.copy() for k,v in net.p.items()}); bad=0
        else:
            bad+=1
            if bad>=10: break
    net.p=best[1]
    ttrain=time.time()-t0
    pt=net.forward(Zte)[0][:,0]*ys+ym
    rmse=float(np.sqrt(np.mean((pt-yt[m["test"]])**2)))
    print(f"{lab}: seed {SEED} GRU test RMSE {rmse:.1f} MW  (val {best[0]:.1f}, epochs {ep+1}, train {ttrain:.1f}s, {nparam} parameters, dim {Z.shape[2]})", flush=True)
    out.append({"set":SET,"target":lab.lower(),"model":"GRU (NumPy, 24 h window)","seed":SEED,"test_RMSE":rmse,"params":nparam,"train_s":round(ttrain,1)})
import os
f=fos.path.join(RESULTS, f"gru_{SET}_seed{SEED}.csv")
pd.DataFrame(out).to_csv(f,index=False)
