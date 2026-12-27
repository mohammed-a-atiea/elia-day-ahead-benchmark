"""Gate-closure feature builder: one origin per delivery day, T = 12:00 Brussels on D-1."""
import json, os
import numpy as np, pandas as pd
import config
ALIGNED=config.ALIGNED
NWPG=os.path.join(config.DATA,"nwp_gate.csv")
OUT=os.path.join(config.DATA,"features.csv.gz")

df=pd.read_csv(ALIGNED,index_col=0,parse_dates=True); df.index=pd.to_datetime(df.index,utc=True)
rep=json.load(open(config.DATASET_REPORT))
imputed=set(pd.to_datetime(rep["imputed_timestamps"],utc=True))
grid=pd.date_range(df.index.min(),df.index.max(),freq="h",tz="UTC")
df=df.reindex(grid)

# physics representations, as in run_multitask.py
ceiling=df["cap_pv_mw"]*df["poa_clear_max_hourly_wm2"]/1000.0
day=ceiling>=1.0
kt=pd.Series(0.0,index=df.index); kt[day]=(df.loc[day,"pv_mw"]/ceiling[day]).clip(0.0,1.2)
p=(df["wind_mw"]/df["cap_wind_total_mw"]).clip(lower=0.0)
v_imp=pd.Series(np.where(p.values>0,(p.values*1701+27)**(1/3),0.0),index=df.index)

S={"load":df["load_mw"].astype(float),"wind":df["wind_mw"].astype(float),"pv":df["pv_mw"].astype(float),
   "windv":v_imp,"kt":kt}

W=pd.read_csv(NWPG,index_col=0,parse_dates=True); W.index=pd.to_datetime(W.index,utc=True)
W=W.reindex(grid)
raw_ok=W.notna().all(axis=1)
W=W.interpolate(limit_direction="both")
rad=np.deg2rad(W["wind_direction_100m"])
W["u100"]=-W["wind_speed_100m"]*np.sin(rad); W["v100"]=-W["wind_speed_100m"]*np.cos(rad)
W["shear"]=W["wind_speed_100m"]-W["wind_speed_10m"]
NWPC=[c for c in W.columns if c not in ("run","delivery_day")]

loc=df.index.tz_convert("Europe/Brussels")
cal=pd.DataFrame({"hour_sin":np.sin(2*np.pi*loc.hour/24),"hour_cos":np.cos(2*np.pi*loc.hour/24),
                  "dow_sin":np.sin(2*np.pi*loc.dayofweek/7),"dow_cos":np.cos(2*np.pi*loc.dayofweek/7),
                  "doy_sin":np.sin(2*np.pi*loc.dayofyear/365.25),"doy_cos":np.cos(2*np.pi*loc.dayofyear/365.25)},
                 index=df.index)

roll={}
for k,s in S.items():
    roll[k]=pd.DataFrame({"r24mean":s.rolling(24).mean(),"r24std":s.rolling(24).std(),
                          "r24max":s.rolling(24).max(),"r24min":s.rolling(24).min(),
                          "r168mean":s.rolling(168).mean()},index=df.index)

first=pd.Timestamp("2020-10-08"); last=pd.Timestamp("2026-10-25")
rows=[]
for D in pd.date_range(first,last,freq="D"):
    Dl=pd.Timestamp(D.strftime("%Y-%m-%d"),tz="Europe/Brussels")
    T=Dl-pd.Timedelta(hours=12)                      # gate closure, local
    Tu=T.tz_convert("UTC")
    L=Tu.floor("h")-pd.Timedelta(hours=2)            # last complete observed hour: Elia stamps the interval start, so the 11:00 record completes at the 12:00 gate
    lo=Dl.tz_convert("UTC"); hi=(pd.Timestamp((D+pd.Timedelta(days=1)).strftime("%Y-%m-%d"),tz="Europe/Brussels")).tz_convert("UTC")
    tgt=pd.date_range(lo,hi,freq="h",tz="UTC")[:-1]
    row={"delivery_day":D.strftime("%Y-%m-%d"),"T_utc":Tu,"L":L}
    ok=True
    for k,s in S.items():
        try:
            v=[s.at[L],s.at[L-pd.Timedelta(hours=1)],s.at[L-pd.Timedelta(hours=2)],
               s.at[L-pd.Timedelta(hours=24)],s.at[L-pd.Timedelta(hours=48)],s.at[L-pd.Timedelta(hours=168)]]
            rr=roll[k].loc[L]
        except KeyError:
            ok=False; break
        if any(pd.isna(x) for x in v) or rr.isna().any(): ok=False; break
        for nm,val in zip(["L0","L1","L2","L24","L48","L168"],v): row[f"{k}_{nm}"]=val
        for nm in ["r24mean","r24std","r24max","r24min","r168mean"]: row[f"{k}_{nm}"]=rr[nm]
    if not ok: continue
    nwp_ok=bool(raw_ok.loc[tgt].all())
    if df.loc[tgt,["load_mw","wind_mw","pv_mw"]].isna().any().any(): continue
    for t in tgt:
        r=dict(row); r["ts"]=t; r["lead_h"]=(t-Tu).total_seconds()/3600; r["nwp_ok"]=nwp_ok
        for c in cal.columns: r[c]=cal.at[t,c]
        for c in NWPC: r[c]=W.at[t,c]
        r["y_load"]=df.at[t,"load_mw"]; r["y_wind"]=df.at[t,"wind_mw"]; r["y_pv"]=df.at[t,"pv_mw"]
        r["y_net"]=r["y_load"]-r["y_wind"]-r["y_pv"]
        r["kt_t"]=kt.at[t]; r["windv_t"]=v_imp.at[t]
        for k in ["load","wind","pv"]:
            r[f"p_old_{k}"]=df[k+"_mw"].shift(24).get(t,np.nan) if False else df[k+"_mw"].at[t-pd.Timedelta(hours=24)] if (t-pd.Timedelta(hours=24)) in df.index else np.nan
            r[f"p_new_{k}"]=r[f"{k}_L0"]
        rows.append(r)
F=pd.DataFrame(rows)
F=F[~F.ts.isin(imputed)]
F.to_csv(OUT,index=False,compression={"method":"gzip","compresslevel":9,"mtime":0})
print("rows",len(F),"days",F.delivery_day.nunique(),"first",F.ts.min(),"last",F.ts.max())
print("cols",len(F.columns))
print("lead hours:",F.lead_h.min(),"-",F.lead_h.max(),"mean %.2f"%F.lead_h.mean())
for nm,(a,b) in {"train":("2024-03-15","2024-09-30"),"val":("2024-10-01","2025-09-30"),"test":("2025-10-01","2026-10-25")}.items():
    m=(F.delivery_day>=a)&(F.delivery_day<=b)
    print(nm,"hours",int(m.sum()),"days",F.loc[m,"delivery_day"].nunique())
print("NaN total:",int(F.isna().sum().sum()))
print(F[["ts","delivery_day","lead_h","load_L0","load_L24","wind_speed_100m","y_net"]].head(3).to_string())
