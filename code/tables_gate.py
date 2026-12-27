"""Generate the V8 tables from the gate-closure results. One .tex fragment and one .csv per table."""
import os
import numpy as np, pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
G = G; OUT = f"{G}/manuscript/tables"
os.makedirs(OUT, exist_ok=True)
f1 = lambda x: f"{x:,.1f}"

def write(name, caption, note, colspec, header, rows):
    tex = ["\\begin{table}[htbp]", "\\centering", "\\caption{%s}" % caption,
           "\\label{tab:%s}" % name, "\\begin{tabular}{%s}" % colspec, "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"]
    tex += [" & ".join(r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}", "\\par\\smallskip",
            "\\begin{minipage}{\\linewidth}\\footnotesize", note, "\\end{minipage}", "\\end{table}", ""]
    open(f"{OUT}/{name}.tex", "w").write("\n".join(tex))

B = {t: pd.read_csv(f"{G}/results/baselines_clean_{t}.csv") for t in ["load", "wind", "pv"]}
R = pd.read_csv(f"{G}/results/mt_gate_rescored.csv")
nets = R[R.model == "single-task"].groupby(["set", "target"]).rmse_mw.mean()
NAME = {"long|Ridge_nowx": "Ridge, no weather", "short|Ridge_nwp": "Ridge, with weather",
        "long|MLP_nowx": "MLP, no weather", "short|MLP_nwp": "MLP, with weather",
        "any|Persistence_old": "Persistence (24 h)", "any|Persistence_new": "Persistence (frozen)"}
rows5 = []
PR = {t: pd.read_csv(f"{G}/results/preds_clean_{t}.csv") for t in ["load", "wind", "pv"]}
for key, tag in [("any|Persistence_old", "old"), ("any|Persistence_new", "new")]:
    r = [NAME[key]]
    for t in ["load", "wind", "pv"]:
        e = PR[t][f"y_{t}"] - PR[t][f"any|Persistence_{tag}|{t}"]
        r.append(f1(float(np.sqrt(np.mean(e ** 2)))))
    rows5.append(r)
for key in ["long|Ridge_nowx", "short|Ridge_nwp", "long|MLP_nowx", "short|MLP_nwp"]:
    sch, mod = key.split("|")[:2]
    r = [NAME[key]]
    for t in ["load", "wind", "pv"]:
        d = B[t]; m = d[(d.scheme == sch) & (d.model == mod)]
        r.append(f1(m.RMSE.iloc[0]) if len(m) else "--")
    rows5.append(r)
for st, lab in [("raw", "Network, raw targets"), ("phys", "Network, physics targets"),
                ("raw_nwp", "Network, raw targets, with weather"), ("phys_nwp", "Network, physics targets, with weather")]:
    rows5.append([lab] + [f1(nets[(st, t)]) for t in ["load", "wind", "pv"]])
write("gate_tab5", "Day-ahead accuracy at the gate-closure origin, root-mean-square error in MW.",
      "Test block 2025-10-01 to 2026-10-25, 9,361 hours. Persistence rows are the same-hour and "
      "frozen-at-cutoff references. Network rows are the seed mean over ten initialisations of the "
      "shared single-task net; the physics rows score megawatts after the exact inverse transformation.",
      "lrrr", ["Model", "Load", "Wind", "PV"], rows5)
pd.DataFrame(rows5, columns=["model", "load", "wind", "pv"]).to_csv(f"{OUT}/tab5.csv", index=False)

bs = pd.read_csv(f"{G}/results/mt_bootstrap_2d_corrected.csv")
rows6 = []
for _, x in bs.iterrows():
    sm = nets[(x["set"], x["target"])]
    mm = R[(R.model == "multi-task") & (R.set == x["set"]) & (R.target == x["target"])].rmse_mw.mean()
    res = "yes" if (x.both_lo > 0 or x.both_hi < 0) else "no"
    rows6.append([x["set"].replace("_", " + "), x["target"], f1(sm), f1(mm),
                  f"{x.mse_diff/1e3:+,.1f}", f"[{x.both_lo/1e3:,.1f}, {x.both_hi/1e3:,.1f}]", res])
write("gate_tab6b", "Multi-task against single-task at the gate-closure origin, ten seeds.",
      "Difference is the paired change in mean squared error, multi-task minus single-task, in "
      "thousands of MW squared; positive means the multi-task net is worse. Intervals are 95 per cent, "
      "from a two-dimensional bootstrap over seeds and 168-hour moving blocks, 1,000 replicates. The "
      "statistical unit is the (seed, time-block) pair, ten by 56. Eight of twelve cells do not resolve; "
      "the claim of the section is the resolved cells, not the count of cells whose seed mean carries "
      "the expected sign.",
      "llrrrl", ["Representation", "Target", "Single", "Multi", "Difference", "95\\% CI", "Resolved"], rows6)
pd.DataFrame(rows6, columns=["representation", "target", "single", "multi", "diff_kMW2", "ci", "resolved"]).to_csv(f"{OUT}/tab6b.csv", index=False)

pt = pd.read_csv(f"{G}/results/phys_table.csv")
p = pt.groupby(["scheme", "target", "learner", "rep"]).rmse_mw.mean().unstack()
rows8 = []
for (sch, tgt, lrn), x in p.iterrows():
    rows8.append([sch.replace("_", " "), tgt, {"ridge": "Ridge", "mlp": "MLP"}[lrn],
                  f1(x["raw"]), f1(x["phys"]), f"{x['phys']-x['raw']:+,.1f}"])
for tgt in ["wind", "pv"]:
    rows8.append(["long nowx", tgt, "Network", f1(nets[("raw", tgt)]), f1(nets[("phys", tgt)]),
                  f"{nets[('phys', tgt)]-nets[('raw', tgt)]:+,.1f}"])
for tgt in ["wind", "pv"]:
    rows8.append(["short nwp", tgt, "Network", f1(nets[("raw_nwp", tgt)]), f1(nets[("phys_nwp", tgt)]),
                  f"{nets[('phys_nwp', tgt)]-nets[('raw_nwp', tgt)]:+,.1f}"])
write("gate_tab8", "Physics-guided targets against raw megawatt targets, three learners.",
      "Targets standardised on the training block in every arm; identical features within a "
      "representation, identical splits and budgets. Physics megawatts are the predicted clear-sky index "
      "times the clear-sky envelope and the predicted implied speed through the power curve. MLP rows "
      "are the seed mean over three initialisations, network rows over ten. Negative differences mean "
      "the physics representation is better.",
      "lllrrr", ["Window", "Target", "Learner", "Raw", "Physics", "Change"], rows8)
pd.DataFrame(rows8, columns=["window", "target", "learner", "raw", "physics", "change"]).to_csv(f"{OUT}/tab8.csv", index=False)

s = pd.read_csv(f"{G}/results/settlement_gate_two_stage.csv")
rows9 = []
for _, x in s.iterrows():
    rows9.append([x.model, f1(x.net_rmse), f"{x.bias:+,.1f}", f1(x.DA), f1(x.IMB), f1(x.TOT),
                  "--" if pd.isna(x.rank_TOT) else str(int(x.rank_TOT)),
                  "--" if pd.isna(x.rank_RMSE) else str(int(x.rank_RMSE))])
write("gate_tab9", "Settlement at the gate-closure origin, million euro over the test block.",
      "Day-ahead term is the scheduled net load bought at the realised day-ahead price; imbalance term "
      "is the residual settled at Elia's single imbalance price; total is their sum. Perfect foresight "
      "is the bound and is excluded from the ranking. No pairwise difference between models resolves "
      "under a paired moving-block bootstrap; the only resolved comparisons are against perfect foresight.",
      "lrrrrrrr", ["Schedule", "RMSE MW", "Bias MW", "Day-ahead", "Imbalance", "Total", "Rank cost", "Rank RMSE"], rows9)
s.to_csv(f"{OUT}/tab9.csv", index=False)

g = pd.read_csv(f"{G}/results/settlement_regimes.csv")
rows10 = []
for reg in ["negative-spread months", "positive-spread months"]:
    d = g[g.regime == reg].sort_values("tot_meur")
    rows10.append(["\\emph{%s (%.0f h, mean spread %+.2f EUR/MWh)}" % (reg, d.hours.iloc[0], d.mean_spread.iloc[0]), "", "", ""])
    for _, x in d.iterrows():
        rows10.append(["\\quad " + x.model, f1(x.rmse), f1(x.spread_cost), f1(x.tot_meur)])
write("gate_tab10", "Settlement cost by day-ahead to imbalance spread regime.",
      "The block is split by the sign of the monthly mean spread: five negative months, 3,672 hours; "
      "nine positive months, 5,689 hours. Rows are ordered by total cost within each regime. The rank "
      "correlation between accuracy and cost is minus 0.371 in the negative regime and plus 0.371 in "
      "the positive one.",
      "lrrr", ["Schedule", "RMSE MW", "Spread-priced MEUR", "Total MEUR"], rows10)
g.to_csv(f"{OUT}/tab10.csv", index=False)

r_ = pd.read_csv(f"{G}/results/spatial_wind_ridge_union.csv")
n_ = pd.read_csv(f"{G}/results/spatial_wind_nn_union.csv")
rows11 = []
for v, lab in [("centroid", "Centroid, one point"), ("fivepoint", "Five points"), ("weighted", "Capacity-weighted mean")]:
    rows11.append([lab, f1(r_[r_.variant == v].rmse.iloc[0]), f1(n_[n_.variant == v].rmse_mean.iloc[0])])
write("gate_tab11", "Where the weather is read: wind error against the spatial input.",
      "Same gate closure, same lead alignment, same features otherwise; short window, test block "
      "2025-10-01 to 2026-10-25. The centroid row reads 857.0 MW against 860.7 MW in Table 5 because "
      "this run is restricted to hours where all five points exist. Network rows are the seed mean over "
      "ten initialisations.",
      "lrr", ["Input", "Ridge MW", "Network MW"], rows11)
pd.DataFrame(rows11, columns=["input", "ridge", "network"]).to_csv(f"{OUT}/tab11.csv", index=False)
print("wrote", sorted(os.listdir(OUT)))
