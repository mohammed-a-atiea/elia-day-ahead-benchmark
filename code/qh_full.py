"""Quarter-hourly settlement of the existing hourly schedules against native 15-minute actuals and prices."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
T0=pd.Timestamp("2025-10-01",tz="UTC"); T1=pd.Timestamp("2026-10-25 23:00",tz="UTC")
df=pd.read_csv(ALIGNED,index_col=0,parse_dates=True); df.index=pd.to_datetime(df.index,utc=True)

# --- native 15-minute actuals -------------------------------------------------
ld=pd.read_csv(os.path.join(RAW, "load.csv"),encoding="utf-8-sig"); ld["datetime"]=pd.to_datetime(ld["datetime"],utc=True,errors="coerce")
ld=ld.groupby("datetime").totalload.sum()
w=pd.read_csv(raw("wind_q.csv"),encoding="utf-8-sig",parse_dates=["datetime"])
on=w[w.offshoreonshore=="Onshore"].groupby("datetime").measured.sum()
off=w[w.offshoreonshore=="Offshore"].groupby("datetime").measured.sum().clip(lower=0.0)
wt=(on.add(off,fill_value=0)).sort_index()
pv=pd.read_csv(raw("pv_q.csv"),encoding="utf-8-sig",parse_dates=["datetime"]).set_index("datetime").measured.sort_index()
q=pd.DataFrame({"load":ld,"wind":wt,"pv":pv}).sort_index()
q=q[(q.index>=T0)&(q.index<=T1+pd.Timedelta(minutes=45))]
print("quarters:",len(q),"| observed load %.1f%% wind %.1f%% pv %.1f%%"%(100*q.load.notna().mean(),100*q.wind.notna().mean(),100*q.pv.notna().mean()))
q=q.interpolate(limit_direction="both")
q["net"]=q.load-q.wind-q.pv
h=q.net.resample("h").mean().reindex(df.index)
m=h.notna()&df.net_load_mw.notna()
d=(h[m]-df.net_load_mw[m])
print("VALIDATION net load: hours %d  mean diff %+.2f MW  max |diff| %.2f  corr %.6f"%(m.sum(),d.mean(),d.abs().max(),h[m].corr(df.net_load_mw[m])))
# per-component too
for nm,ser,col in [("load",q.load,"load_mw"),("wind",q.wind,"wind_mw"),("pv",q.pv,"pv_mw")]:
    hh=ser.resample("h").mean().reindex(df.index); mm=hh.notna()&df[col].notna(); dd=(hh[mm]-df[col][mm])
    print("   %-5s mean %+.2f max %.2f"%(nm,dd.mean(),dd.abs().max()))

# --- prices -------------------------------------------------------------------
def load_da(p):
    d=pd.read_csv(p,dtype=str)
    t=pd.to_datetime(d["MTU (UTC)"].str.split(" - ").str[0],format="%d/%m/%Y %H:%M:%S",utc=True)
    return pd.Series(pd.to_numeric(d["Day-ahead Price (EUR/MWh)"],errors="coerce").values,index=t).sort_index()
# the two quarter-hourly ENTSO-E A44 exports for the Belgian bidding zone, 2025 and 2026;
# not redistributed (the archive ships the hourly series in data/da_entsoe_be.json instead),
# so they must be placed in data/raw/ under these names
daq=pd.concat([load_da(raw("entsoe_a44_BE_2025.csv")),load_da(raw("entsoe_a44_BE_2026.csv"))])
daq=daq[~daq.index.duplicated()].sort_index()
def imb(p):
    d=pd.read_csv(p,parse_dates=["datetime"])
    for c in ["marginalincrementalprice","marginaldecrementalprice"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d.set_index("datetime")[["marginalincrementalprice","marginaldecrementalprice"]]
imbq=pd.concat([imb(IMB_VAL),imb(IMB)]); imbq=imbq[~imbq.index.duplicated()].sort_index()

preds=pd.read_csv(os.path.join(RESULTS, "test_preds.csv"),index_col=0,parse_dates=True); preds.index=pd.to_datetime(preds.index,utc=True)
preds=preds[(preds.index>=T0)&(preds.index<=T1)]
models=["Persistence","Ridge_nowx","Ridge_nwp","MLP_nwp","MultiTask_nwp"]
sch=pd.DataFrame({m:(preds[f"{m}|load_mw"]-preds[f"{m}|wind_mw"]-preds[f"{m}|pv_mw"]) for m in models})
idx=sch.dropna().index
qh=pd.date_range(idx.min(),idx.max()+pd.Timedelta(minutes=45),freq="15min",tz="UTC")[:-1]
act_q=q.net.reindex(qh)
da_q=daq.reindex(qh); inc_q=imbq.marginalincrementalprice.reindex(qh); dec_q=imbq.marginaldecrementalprice.reindex(qh)
print("price completeness in the block: da %.1f%% inc %.1f%% dec %.1f%%"%(100*da_q.notna().mean(),100*inc_q.notna().mean(),100*dec_q.notna().mean()))

rows=[]
for m in models:
    s=sch[m]
    # hourly (paper)
    dd=df.net_load_mw.reindex(idx)-s
    hourly=(np.nansum(daq.resample("h").mean().reindex(idx)*s)+np.nansum(np.where(dd>0,dd*imbq.marginalincrementalprice.resample("h").mean().reindex(idx),dd*imbq.marginaldecrementalprice.resample("h").mean().reindex(idx))))/1e6
    # quarter-hourly: flat schedule, native 15-min actual
    sq=s.reindex(qh,method="ffill"); dq=act_q-sq
    qcost=(np.nansum(da_q*sq)*0.25+np.nansum(np.where(dq>0,dq*inc_q,dq*dec_q))*0.25)/1e6
    # price-only: flat actual
    aq_flat=df.net_load_mw.reindex(idx).reindex(qh,method="ffill"); dqf=aq_flat-sq
    ponly=(np.nansum(da_q*sq)*0.25+np.nansum(np.where(dqf>0,dqf*inc_q,dqf*dec_q))*0.25)/1e6
    rows.append(dict(model=m,hourly=hourly,qh=qcost,diff=qcost-hourly,price_only=ponly,actual_only=qcost-ponly))
r=pd.DataFrame(rows)
dsp=pd.read_csv(os.path.join(RESULTS, "dispatch_full.csv")).set_index("model")
r["rmse"]=dsp.RMSE.reindex(models).values; r["paper_hourly"]=dsp.TOTAL_MEUR.reindex(models).values
r["rank_h"]=r.hourly.rank().astype(int); r["rank_q"]=r.qh.rank().astype(int)
pd.set_option("display.width",220)
print(r.round(1).to_string(index=False))
print("spearman(RMSE, hourly)  %.3f"%spearmanr(r.rmse,r.hourly).statistic)
print("spearman(RMSE, quarter-hourly) %.3f"%spearmanr(r.rmse,r.qh).statistic)
print("ordering hourly:",list(r.sort_values("hourly").model),"\nordering qh    :",list(r.sort_values("qh").model))
r.to_csv(os.path.join(RESULTS, "qh_full.csv"),index=False)
