"""Block-length, p-value and multiplicity analysis for the 18 multi-task cells.

Same design as mt_analyse.py (moving-block bootstrap over test hours, seed 7, 2,000 draws),
extended to four block lengths and to a Holm correction across the 18 cells.
"""
import numpy as np, pandas as pd
d = pd.read_csv("/downloads/work/mt_seeds.csv")
sets = ["raw","physics","short_base","short_nwp","honest","perfect"]
targets = ["load","wind","pv"]
LENS = (24,72,168,336); NB = 2000
rng = np.random.default_rng(7)
rows=[]
for s in sets:
    for k in targets:
        sub=d[(d.set==s)&(d.target==k)]
        sng=sub[sub.model=="single-task"].sort_values("seed"); mul=sub[sub.model=="multi-task"].sort_values("seed")
        dif=mul.rmse.values-sng.rmse.values
        j=targets.index(k); es=[]; em=[]
        for sd in range(10):
            z=np.load(f"/downloads/work/preds_mt/{s}_{sd}.npz")
            es.append((z["ytrue"][:,j]-z["single"][:,j])**2); em.append((z["ytrue"][:,j]-z["multi"][:,j])**2)
        es=np.array(es); em=np.array(em); n=es.shape[1]
        out={"set":s,"target":k,"diff":round(float(dif.mean()),1)}
        for L in LENS:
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
r.to_csv("/downloads/work/mt_stats_raw.csv",index=False)
h=r.sort_values("p168").reset_index(drop=True)
m=len(h); h["holm"]=np.minimum(np.maximum.accumulate((m-np.arange(m))*h.p168),1)
h.to_csv("/downloads/work/mt_stats.csv",index=False)
print(h[["set","target","diff","lo24","hi24","lo72","hi72","lo168","hi168","p168","lo336","hi336","holm"]].to_string(index=False))
for L in LENS: print(f"block {L}: intervals above zero {int((h[f'lo{L}']>0).sum())}")
print("Holm 5%:", int((h.holm<0.05).sum()), "| cells:", list(h.loc[h.holm<0.05].set+"_"+h.loc[h.holm<0.05].target))
# refresh Table 6's intervals from the same bootstrap so both tables agree
summ=pd.read_csv("/downloads/work/mt_seeds_summary.csv")
key={(x.set,x.target):x for x in r.itertuples()}
summ["ci_lo"]=[key[(x.set,x.target)].lo168 for x in summ.itertuples()]
summ["ci_hi"]=[key[(x.set,x.target)].hi168 for x in summ.itertuples()]
summ.to_csv("/downloads/work/mt_seeds_summary.csv",index=False)
print("summary refreshed; resolved at 168h:", int((summ.ci_lo>0).sum()))
