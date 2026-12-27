import os
"""Figure 3 at the gate-closure origin: wind RMSE for persistence, ridge without
weather, ridge with lagged observed weather, ridge with day-1 NWP, and the
observed-at-target-hour reference."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
OUT = f"{G}/manuscript/figures/fig3_wind_nwp.png"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
B = pd.read_csv(f"{G}/results/baselines_clean_wind.csv")
W = pd.read_csv(f"{G}/results/weather_controls.csv")
g = lambda sch, mod: float(B[(B.scheme == sch) & (B.model == mod)].RMSE.iloc[0])
w = lambda wx: float(W[(W.target == "wind") & (W.weather == wx)].RMSE.iloc[0])

PR = pd.read_csv(f"{G}/results/preds_clean_wind.csv")
e = PR["y_wind"] - PR["any|Persistence_old|wind"]
pers = float(np.sqrt(np.mean(e ** 2)))
vals = [pers, g("short", "Ridge_nowx"), w("lag"), g("short", "Ridge_nwp")]
names = ["Persistence", "Ridge\nno weather", "Ridge\nlagged observed", "Ridge\nday-1 NWP"]
ref = w("tgt")
cols = ["#9e9e9e", "#90a4ae", "#90a4ae", "#2e7d32"]

fig, ax = plt.subplots(figsize=(6.5, 2.9))
b = ax.bar(names, vals, color=cols, width=0.6)
for r, v in zip(b, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 20, f"{v:,.0f}", ha="center", fontsize=7)
ax.axhline(ref, color="#c62828", ls=":", lw=1.0)
ax.text(-0.45, 1805, f"dotted: observed weather at the target hour, {ref:,.0f} MW (two columns, not a ceiling)",
        color="#c62828", ha="left", fontsize=6.5)
ax.set_ylabel("Wind RMSE (MW)")
ax.set_ylim(0, 1900)
ax.set_title("Wind: what closes the 24 h gap (short window, same test period)", loc="left")
fig.tight_layout(); fig.savefig(OUT, dpi=200); plt.close(fig)
print(vals, ref)
