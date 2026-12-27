import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
OUT = f"{G}/manuscript/figures"
os.makedirs(OUT, exist_ok=True)
s = pd.read_csv(f"{G}/results/settlement_gate_two_stage.csv")
s = s[s.model != "Perfect foresight"].copy()
s["rank_cost"] = s.TOT.rank()
s["rank_rmse"] = s.net_rmse.rank()
lab = {"Persistence (frozen at the cutoff)": "Persistence, frozen",
       "Persistence (same hour, previous day)": "Persistence, 24 h",
       "Ridge, with weather": "Ridge, weather",
       "Ridge, no weather": "Ridge, no weather",
       "Single-task neural net, with weather": "Single-task net",
       "Multi-task net, with weather": "Multi-task net",
       "Elia day-ahead forecast (operator reference)": "Elia day-ahead"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160})

fig, ax = plt.subplots(figsize=(5.0, 4.2))
for _, r in s.iterrows():
    same = abs(r.rank_rmse - r.rank_cost) < 0.5
    ax.plot([1, 2], [r.rank_rmse, r.rank_cost], "-o",
            color="#2f7d5d" if same else "#b03a2e", lw=1.6, ms=5)
    ax.text(0.93, r.rank_rmse, lab[r.model], ha="right", va="center", fontsize=7.5)
    ax.text(2.07, r.rank_cost, lab[r.model], ha="left", va="center", fontsize=7.5)
ax.set_xlim(0.10, 2.90); ax.set_xticks([1, 2])
ax.tick_params(axis="y", labelleft=False)
ax.set_xticklabels(["rank by net-load RMSE", "rank by settlement cost"])
ax.invert_yaxis(); ax.set_ylabel("rank (1 = best)")
ax.set_title("Accuracy rank against cost rank, seven schedules", fontsize=9)
ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_rank_divergence.png"); plt.close(fig)
print("fig7 written; rank correlation %.3f" % s.net_rmse.corr(s.TOT, method="spearman"))

d = pd.read_csv(f"{G}/results/settlement_gate_two_stage.csv")
bound = d[d.model == "Perfect foresight"].TOT.iloc[0]
d = d[d.model != "Perfect foresight"].sort_values("TOT")
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.bar(range(len(d)), d.TOT, color="#3b6ea5", alpha=0.85)
ax.axhline(bound, color="crimson", ls="--", lw=1.3,
           label="perfect foresight, %.1f MEUR" % bound)
ax.set_xticks(range(len(d)))
ax.set_xticklabels([lab[m] for m in d.model], rotation=25, ha="right", fontsize=7.5)
ax.set_ylim(bound - 400, d.TOT.max() + 120)
ax.set_ylabel("settlement cost, million euro")
ax.set_title("Total cost against the perfect-foresight bound", fontsize=9)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig8_cost_decomposition.png"); plt.close(fig)
print("fig8 written; bound %.1f, worst %.1f, spread %.1f" % (bound, d.TOT.max(), d.TOT.max() - d.TOT.min()))
