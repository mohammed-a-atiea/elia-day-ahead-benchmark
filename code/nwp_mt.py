import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1, IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT, ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, CODE, result, figure)
import json, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
src=open(os.path.join(CODE, 'multitask_np.py')).read()
exec(src.split(chr(10)+'rows = []'+chr(10))[0])
SPLITS.clear(); SPLITS.update({"train":("2024-02-01","2024-09-30 23:59:59"),"val":("2024-10-01","2025-09-30 23:59:59"),"test":("2025-10-01","2026-10-25 23:59:59")})
h=json.load(open(NWP))['hourly']
W=pd.DataFrame({k:v for k,v in h.items() if k!='time'},index=pd.to_datetime(h['time'],utc=True)).reindex(df.index)
W=W.drop(columns=[c for c in W.columns if W[c].isna().all()])
for c in W.columns: W[c]=W[c].interpolate(limit_direction='both')
rad=np.deg2rad(W['wind_direction_100m_previous_day1'])
W['u100']=-W['wind_speed_100m_previous_day1']*np.sin(rad); W['v100']=-W['wind_speed_100m_previous_day1']*np.cos(rad)
W['shear']=W['wind_speed_100m_previous_day1']-W['wind_speed_10m_previous_day1']
WB=W[[c for c in W.columns if c.endswith('previous_day1')]+['u100','v100','shear']].add_prefix('nwp_')
rows=[]
for SET,use_wx in [('short_base',False),('short_nwp',True)]:
    f=union_features(series_raw)
    if use_wx: f=f.join(WB)
    f=f.dropna(); f=f[~f.index.isin(imputed)]
    y=pd.DataFrame({k:series_raw[k].reindex(f.index).values for k in series_raw},index=f.index)
    sm=split_mask(f.index); tr,va,te=sm['train'],sm['val'],sm['test']
    xs=StandardScaler().fit(f[tr].values)
    Xtr,Xva,Xte=xs.transform(f[tr].values),xs.transform(f[va].values),xs.transform(f[te].values)
    ys=StandardScaler().fit(y[tr].values); Ytr,Yva=ys.transform(y[tr].values),ys.transform(y[va].values)
    idx=f.index[te]; single={}
    for j,k in enumerate(smap_k:=[k for k in series_raw]):
        net=train_mlp(Xtr,Ytr[:,[j]],Xva,Yva[:,[j]])
        single[k]=net(Xte)[:,0]*ys.scale_[j]+ys.mean_[j]
    mt=train_mlp(Xtr,Ytr,Xva,Yva); P=ys.inverse_transform(mt(Xte))
    for j,k in enumerate(smap_k):
        yt=true_mw[k].reindex(idx).values
        for lab,pred in [('single-task',single[k]),('multi-task',P[:,j])]:
            rm=mean_squared_error(yt,pred)**.5
            rows.append({'set':SET,'model':lab,'target':k,'RMSE_MW':round(rm,1),'MAE_MW':round(mean_absolute_error(yt,pred),1),'R2':round(r2_score(yt,pred),4),'rmse':rm})
    print('done',SET,'train',len(Xtr),flush=True)
r=pd.DataFrame(rows); r['skill_vs_single']=np.nan
for s in r.set.unique():
    for k in r.target.unique():
        b=r[(r.set==s)&(r.target==k)&(r.model=='single-task')].rmse.iloc[0]
        sel=(r.set==s)&(r.target==k); r.loc[sel,'skill_vs_single']=1-r.loc[sel,'rmse']/b
print(r.drop(columns=['rmse']).to_string(index=False)); r.to_csv(os.path.join(RESULTS, 'nwp_multitask.csv'),index=False)
