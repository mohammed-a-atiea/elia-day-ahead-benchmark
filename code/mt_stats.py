"""Block-length, p-value and multiplicity analysis for the 18 multi-task cells.

Same design as mt_analyse.py (moving-block bootstrap over test hours, generator seed 7), with
1,000 draws at each of four block lengths and a Holm correction across the 18 cells. This script also
writes results/mt_seeds_summary.csv, the table Table 6 is built from, so that the CSV in the archive is
reproducible from the shipped code: the seed-level statistics come from mt_seeds.csv and the interval
columns come from the 168-hour bootstrap computed here.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import numpy as np, pandas as pd
d = pd.read_csv(os.path.join(RESULTS, "mt_seeds.csv"))
sets = ["raw","physics","short_base","short_nwp","honest","perfect"]
targets = ["load","wind","pv"]
LENS = (24,72,168,336); NB = 1000
rng = np.random.default_rng(7)
rows=[]
for s in sets:
    for k in targets:
        sub=d[(d.set==s)&(d.target==k)]
        sng=sub[sub.model=="single-task"].sort_values("seed"); mul=sub[sub.model=="multi-task"].sort_values("seed")
        dif=mul.rmse.values-sng.rmse.values
        j=targets.index(k); es=[]; em=[]
        for sd in range(10):
            z=np.load(os.path.join(RESULTS, "preds_mt", f"{s}_{sd}.npz"))
            es.append((z["ytrue"][:,j]-z["single"][:,j])**2); em.append((z["ytrue"][:,j]-z["multi"][:,j])**2)
        es=np.array(es); em=np.array(em); n=es.shape[1]
        out={"set":s,"target":k,"diff":round(float(dif.mean()),1)}
        for L in LENS:
            rng=np.random.default_rng(7)   # re-seeded at each block length, as in the published run
            nb=int(np.ceil(n/L))
            IX=np.stack([np.concatenate([np.arange(st,st+L) for st in rng.integers(0,n-L+1,nb)])[:n] for _ in range(NB)])
            boots=np.empty(NB)
            for b in range(0,NB,200):
                ix=IX[b:b+200]
                rs=np.sqrt(es[:,ix].mean(2)).mean(0); rm=np.sqrt(em[:,ix].mean(2)).mean(0)
                boots[b:b+200]=rm-rs
            out[f"lo{L}"]=round(float(np.percentile(boots,2.5)),1)
            out[f"hi{L}"]=round(float(np.percentile(boots,97.5)),1)
            out[f"p{L}"]=round(float(2*min((boots<=0).mean(),(boots>=0).mean())),4)
        rows.append(out)
r=pd.DataFrame(rows)
r.to_csv(os.path.join(RESULTS, "mt_stats_raw.csv"),index=False)
h=r.sort_values("p168").reset_index(drop=True)
m=len(h); h["holm"]=np.minimum(np.maximum.accumulate((m-np.arange(m))*h.p168),1)
h.to_csv(os.path.join(RESULTS, "mt_stats.csv"),index=False)
print(h[["set","target","diff","lo24","hi24","lo72","hi72","lo168","hi168","p168","lo336","hi336","holm"]].to_string(index=False))
for L in LENS: print(f"block {L}: intervals above zero {int((h[f'lo{L}']>0).sum())}")
print("Holm 5%:", int((h.holm<0.05).sum()), "| cells:", list(h.loc[h.holm<0.05].set+"_"+h.loc[h.holm<0.05].target))
# ---- write results/mt_seeds_summary.csv, the table Table 6 is built from -------------------
key={(x.set,x.target):x for x in r.itertuples()}
summ=[]
for s_ in sets:
    for k_ in targets:
        sub=d[(d.set==s_)&(d.target==k_)]
        sng=sub[sub.model=="single-task"].sort_values("seed"); mul=sub[sub.model=="multi-task"].sort_values("seed")
        dif=mul.rmse.values-sng.rmse.values
        kk=key[(s_,k_)]
        summ.append(dict(
            set=s_, target=k_,
            single_rmse=round(sng.rmse.mean(),1), single_sd=round(sng.rmse.std(ddof=1),1),
            multi_rmse=round(mul.rmse.mean(),1), multi_sd=round(mul.rmse.std(ddof=1),1),
            single_mae=round(sng.mae.mean(),1), single_mae_sd=round(sng.mae.std(ddof=1),1),
            multi_mae=round(mul.mae.mean(),1), multi_mae_sd=round(mul.mae.std(ddof=1),1),
            diff=round(float(dif.mean()),1), diff_sd=round(dif.std(ddof=1),1),
            ci_lo=kk.lo168, ci_hi=kk.hi168,
            wins=int((dif<0).sum()), losses=int((dif>0).sum()),
            sign_flip=bool((dif>0).any() and (dif<0).any()),
            pct=round(100*round(float(dif.mean()),1)/round(float(sng.rmse.mean()),1),1)))
summ=pd.DataFrame(summ)
summ.to_csv(os.path.join(RESULTS, "mt_seeds_summary.csv"),index=False)
print("summary written:", len(summ), "cells; resolved at 168h:", int((summ.ci_lo>0).sum()))
