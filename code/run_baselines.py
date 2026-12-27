"""Single-target baselines at the gate-closure origin. Two schemes: long window without weather
(2020-10-09..2024-09-30) and short window with/without weather (2024-03-15..2024-09-30)."""
import os
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
G=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
ONLY=sys.argv[1] if len(sys.argv)>1 else "all"
F=pd.read_csv(os.path.join(G,"data/features.csv.gz"),parse_dates=["ts"]).sort_values("ts").reset_index(drop=True)
CAL=["hour_sin","hour_cos","dow_sin","dow_cos","doy_sin","doy_cos"]
NWP=["wind_speed_100m","wind_direction_100m","wind_speed_10m","wind_gusts_10m","temperature_2m",
     "shortwave_radiation","cloud_cover","relative_humidity_2m","surface_pressure","boundary_layer_height",
     "u100","v100","shear"]
def block(k): return [f"{k}_{s}" for s in ["L0","L1","L2","L24","L48","L168","r24mean","r24std","r24max","r24min","r168mean"]]
VAL=("2024-10-01","2025-09-30"); TEST=("2025-10-01","2026-10-25")
SCHEMES={"long":{"train":("2020-10-09","2024-09-30"),"rows":np.ones(len(F),bool)},
         "short":{"train":("2024-03-15","2024-09-30"),"rows":F.nwp_ok.values}}
def mask(a,b): return ((F.delivery_day>=a)&(F.delivery_day<=b)).values
te0=mask(*TEST)
store=[]; rows=[]; P=F.loc[mask(*TEST),["ts","delivery_day","y_load","y_wind","y_pv","y_net"]].copy()
for sch,d in SCHEMES.items():
    tr=mask(*d["train"])&d["rows"]; va=mask(*VAL)&d["rows"]; te=mask(*TEST)&d["rows"]
    for tgt in ["load","wind","pv"]:
        if ONLY!="all" and tgt!=ONLY: continue
        y=F[f"y_{tgt}"].values
        for wx,tag in [(False,"nowx"),(True,"nwp")]:
            if wx and sch=="long": continue
            feats=CAL+block(tgt)+(NWP if wx else [])
            X=F[feats].values
            best=None
            for a in [0.01,0.1,1.0,10.0,100.0,1000.0]:
                r=make_pipeline(StandardScaler(),Ridge(alpha=a)); r.fit(X[tr],y[tr])
                e=mean_squared_error(y[va],r.predict(X[va]))**0.5
                if best is None or e<best[0]: best=(e,a,r)
            pr=best[2].predict(X[te])
            m=MLPRegressor(hidden_layer_sizes=(64,32),activation="relu",alpha=1e-4,learning_rate_init=1e-3,
                           max_iter=2000,early_stopping=True,n_iter_no_change=15,validation_fraction=0.1,
                           shuffle=False,random_state=42)
            m.fit(X[tr],y[tr]); pm=m.predict(X[te])
            print("DBG",sch,tgt,tag,"n_tr",int(tr.sum()),"nfeat",len(feats),"n_iter",m.n_iter_,"val %.1f"%mean_squared_error(y[va],m.predict(X[va]))**0.5,"test %.1f"%mean_squared_error(y[te],pm)**0.5,flush=True)
            if sch=="short" and tgt=="load" and tag=="nowx":
                m2=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),activation="relu",alpha=1e-4,learning_rate_init=1e-3,max_iter=2000,early_stopping=True,n_iter_no_change=15,validation_fraction=0.1,shuffle=False,random_state=42))
                m2.fit(X[tr],y[tr])
                print("DBG2 n_iter",m2.named_steps["mlpregressor"].n_iter_,"val %.1f"%mean_squared_error(y[va],m2.predict(X[va]))**0.5,"test %.1f"%mean_squared_error(y[te],m2.predict(X[te]))**0.5,"X0",X[tr][0][:3],"y0",y[tr][0],flush=True)
            for nm,p in [(f"Ridge_{tag}",pr),(f"MLP_{tag}",pm)]:
                store.append((sch,nm,tgt,p))
                pd.DataFrame(rows).to_csv(os.path.join(G,"results/baselines_gate_partial.csv"),index=False)
                rows.append(dict(scheme=sch,target=tgt,model=nm,n_train=int(tr.sum()),
                    RMSE=mean_squared_error(y[te],p)**0.5,MAE=mean_absolute_error(y[te],p),
                    R2=r2_score(y[te],p),bias=float(np.mean(p-y[te]))))
    # persistences (identical in both schemes; test rows identical)
    for tgt in ["load","wind","pv"]:
        for nm,lab in [("p_old_","Persistence_old"),("p_new_","Persistence_new")]:
            p=F.loc[te0,f"{nm}{tgt}"].values; y=F.loc[te0,f"y_{tgt}"].values
            rows.append(dict(scheme=sch,target=tgt,model=lab,n_train=0,
                RMSE=mean_squared_error(y,p)**0.5,MAE=mean_absolute_error(y,p),R2=r2_score(y,p),
                bias=float(np.mean(p-y))))
R=pd.DataFrame(rows)
for (sch,tgt),g in R.groupby(["scheme","target"]):
    b=float(g.loc[g.model=="Persistence_old","RMSE"].iloc[0])
    R.loc[g.index,"skill_vs_persistence_old"]=1-g.RMSE/b
pd.set_option("display.width",220)
print(R.round(2).to_string(index=False))
R.to_csv(os.path.join(G,f"results/baselines_gate_{ONLY}.csv"),index=False)
# store test predictions for settlement: rerun the four fitted variants per target
for sch,d in SCHEMES.items():
    tr=mask(*d["train"])&d["rows"]; va=mask(*VAL)&d["rows"]; te=mask(*TEST)&d["rows"]
    for tgt in ["load","wind","pv"]:
        if ONLY!="all" and tgt!=ONLY: continue
        y=F[f"y_{tgt}"].values
        for wx,tag in [(False,"nowx"),(True,"nwp")]:
            if wx and sch=="long": continue
            feats=CAL+block(tgt)+(NWP if wx else []); X=F[feats].values
            best=None
            for a in [0.01,0.1,1.0,10.0,100.0,1000.0]:
                r=make_pipeline(StandardScaler(),Ridge(alpha=a)); r.fit(X[tr],y[tr])
                e=mean_squared_error(y[va],r.predict(X[va]))**0.5
                if best is None or e<best[0]: best=(e,a,r)
            m=MLPRegressor(hidden_layer_sizes=(64,32),activation="relu",alpha=1e-4,learning_rate_init=1e-3,
                           max_iter=2000,early_stopping=True,n_iter_no_change=15,validation_fraction=0.1,
                           shuffle=False,random_state=42)
            m.fit(X[tr],y[tr])
            P.loc[P.index[te[te0]],f"{sch}|Ridge_{tag}|{tgt}"]=best[2].predict(X[te])
            P.loc[P.index[te[te0]],f"{sch}|MLP_{tag}|{tgt}"]=m.predict(X[te])
for nm in ["Persistence_old","Persistence_new"]:
    for tgt in ["load","wind","pv"]:
        P[f"any|{nm}|{tgt}"]=F.loc[mask(*TEST),("p_old_" if nm=="Persistence_old" else "p_new_")+tgt].values
P=P.drop(columns=[c for c in P.columns if P[c].isna().all()])
P.to_csv(os.path.join(G,f"results/test_preds_gate_{ONLY}.csv"),index=False)
print("\npreds",P.shape,"cols",[c for c in P.columns if "|" in c])
te0=mask(*TEST)
for sch,nm,tgt,p in store:
    P[f"{sch}|{nm}|{tgt}"]=p
for nm in ["Persistence_old","Persistence_new"]:
    for tgt in ["load","wind","pv"]:
        P[f"any|{nm}|{tgt}"]=F.loc[te0,("p_old_" if nm=="Persistence_old" else "p_new_")+tgt].values
P.to_csv(os.path.join(G,f"results/test_preds_gate_{ONLY}.csv"),index=False)
print("preds",P.shape)
