"""Publication figures, 300 dpi."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.rcParams.update({"figure.dpi": 300, "savefig.dpi": 300, "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.0, "figure.autolayout": False})
OUT = FIGURES + os.sep

df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
pr = pd.read_csv(os.path.join(RESULTS, "test_preds.csv"), index_col=0, parse_dates=True)
pr.index = pd.to_datetime(pr.index, utc=True)

# ---- Fig 1: dataset overview --------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6), gridspec_kw={"height_ratios": [1.35, 1]})
w = df.loc["2026-03-02":"2026-03-16"]
ax[0].plot(w.index, w.load_mw, color="#1f4e79", label="Load")
ax[0].plot(w.index, w.wind_mw, color="#2e7d32", label="Wind")
ax[0].plot(w.index, w.pv_mw, color="#c98a00", label="PV")
ax[0].set_ylabel("Power (MW)")
ax[0].set_title("(a) Elia hourly series, 2-16 March 2026 (UTC)", loc="left")
ax[1].plot(w.index, w.net_load_mw, color="#6a1b9a", label="Net load (load - wind - PV)")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("Power (MW)")
_h = ax[0].get_legend_handles_labels()
_h2 = ax[1].get_legend_handles_labels()
fig.legend(_h[0] + _h2[0], _h[1] + _h2[1], ncol=4, loc="lower center", frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.005))
ax[1].set_title("(b) Net load over the same period", loc="left")
for a in ax:
    a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout(rect=[0, 0.06, 1, 1]); fig.savefig(OUT + "fig1_dataset_overview.png"); plt.close(fig)

# ---- Fig 2: test-year forecasts, best vs worst -------------------------------
fig, ax = plt.subplots(3, 1, figsize=(6.5, 6.4), sharex=True)
sl = slice(24 * 7, 24 * 21)
for i, (col, lab) in enumerate([("load_mw", "Load"), ("wind_mw", "Wind"), ("pv_mw", "PV")]):
    ax[i].plot(pr.index[sl], pr[f"Persistence|{col}"].values[sl] * 0, alpha=0)  # keep axis
    ax[i].plot(pr.index[sl], df[col].reindex(pr.index).values[sl], color="k", lw=1.2, label="Observed")
    ax[i].plot(pr.index[sl], pr[f"Ridge_nwp|{col}"].values[sl], color="#c62828", lw=1.0,
               label="Ridge + day-1 NWP")
    ax[i].plot(pr.index[sl], pr[f"Persistence|{col}"].values[sl], color="#9e9e9e", lw=0.9,
               ls="--", label="Persistence (t-24 h)")
    ax[i].set_ylabel(f"{lab} (MW)")
ax[0].set_title("24 h-ahead forecasts on the test period, 8-21 October 2025 (UTC)", loc="left")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h[:3], l[:3], loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout(rect=[0,0.04,1,1]); fig.savefig(OUT + "fig2_forecast_test.png"); plt.close(fig)

# ---- Fig 3: wind, NWP vs controls -------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 2.9))
names = ["Persistence", "Ridge\nno weather", "Ridge\nlagged reanalysis", "Ridge\nday-1 NWP"]
vals = [1429.1, 1194.4, 1176.7, 771.7]
cols = ["#9e9e9e", "#90a4ae", "#90a4ae", "#2e7d32"]
b = ax.bar(names, vals, color=cols, width=0.6)
for r, v in zip(b, vals):
    ax.text(r.get_x() + r.get_width()/2, v + 20, f"{v:.0f}", ha="center", fontsize=7)
ax.axhline(795.7, color="#c62828", ls=":", lw=1.0)
ax.text(-0.45, 860, "perfect-weather reference (reanalysis at t): 796 MW", color="#c62828",
        ha="left", fontsize=6.5)
ax.set_ylabel("Wind RMSE (MW)")
ax.set_ylim(0, 1700)
ax.set_title("Wind: what closes the 24 h gap (short window, same test period)", loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig3_wind_nwp.png"); plt.close(fig)

# ---- Fig 4: RMSE rank vs cost rank ------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.2))
_dd = pd.read_csv(os.path.join(RESULTS, "dispatch_full.csv"))
_dd = _dd[_dd.model != "Perfect foresight"]
_lab = {"MultiTask_nwp": "MultiTask + NWP", "Ridge_nwp": "Ridge + NWP", "MLP_nwp": "MLP + NWP",
        "Persistence": "Persistence", "Ridge_nowx": "Ridge, no weather"}
models = [_lab[m] for m in _dd.model]
rmse_rank = list(_dd.RMSE.rank().astype(int))
cost_rank = list(_dd.TOTAL_MEUR.rank().astype(int))
for m, a, b_, in zip(models, rmse_rank, cost_rank):
    ax.plot([0, 1], [a, b_], "-o", ms=5, lw=1.2,
            color="#2e7d32" if a == b_ else "#c62828")
    ax.text(-0.05, a, m, ha="right", va="center", fontsize=7)
    ax.text(1.05, b_, m, ha="left", va="center", fontsize=7)
ax.set_xlim(-0.75, 1.75); ax.set_ylim(5.6, 0.4)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Rank by net-load RMSE", "Rank by simulated cost"])
ax.set_yticks([1, 2, 3, 4, 5]); ax.grid(False)
ax.set_title("Two rankings, same models, same test period", loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig4_rank_divergence.png"); plt.close(fig)

# ---- Fig 5: tau sweep -------------------------------------------------------
sw = pd.read_csv(os.path.join(RESULTS, "quantile_tau_sweep.csv"))
sw["tau"] = np.round(np.arange(0.50, 0.951, 0.05), 2)
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8))
ax[0].plot(sw.tau, sw.val_cost, "-o", ms=3.5, color="#1f4e79")
l1 = ax[0].axvline(0.55, color="#2e7d32", ls="--", lw=1, label="validation optimum 0.55")
l2 = ax[0].axvline(0.5001, color="#c62828", ls="-", lw=1.3, label="settlement-implied 0.500")
l3 = ax[0].axvline(0.772, color="#9e9e9e", ls=":", lw=1.1, label="imbalance-only formula 0.772")
ax[0].legend(fontsize=5.6, loc="upper left", frameon=False, handlelength=1.6, borderpad=0.1)
ax[0].set_xlabel("quantile level $\\tau$"); ax[0].set_ylabel("Validation cost (M EUR)")
ax[0].set_title("(a) Validation", loc="left")
taus = [0.50, 0.55, 0.772]
costs = [7429.0, 7439.4, 7468.7]
ax[1].plot(taus, costs, "-o", ms=4, color="#6a1b9a", label="quantile level")
ax[1].axhline(7424.6, color="#9e9e9e", ls="--", lw=1, label="mean forecast")
ax[1].axhline(7427.9, color="#2e7d32", ls=":", lw=1, label="multi-task + NWP")
ax[1].legend(fontsize=5.6, loc="upper left", frameon=False, handlelength=1.6, borderpad=0.1)
ax[1].set_xlabel("quantile level $\\tau$"); ax[1].set_ylabel("Test cost (M EUR)")
ax[1].set_title("(b) Test, realised prices", loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig5_tau_sweep.png"); plt.close(fig)

# ---- Fig 6: cost decomposition ----------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 2.9))
d = pd.read_csv(os.path.join(RESULTS, "dispatch_full.csv"))
d = d[d.model != "Perfect foresight"].reset_index(drop=True)
x = np.arange(len(d))
for i, r in d.iterrows():
    ax.plot([i, i], [7151.3, r.TOTAL_MEUR], color="#90a4ae", lw=6, solid_capstyle="butt", zorder=1)
ax.scatter(x, d.TOTAL_MEUR, color="#c62828", s=26, zorder=3)
for i, r in d.iterrows():
    ax.text(i, r.TOTAL_MEUR + 14, f"{r.TOTAL_MEUR:,.0f}\n+{r.TOTAL_MEUR - 7151.3:,.0f}", ha="center",
            fontsize=6.5, color="#c62828")
ax.axhline(7151.3, color="#2e7d32", ls="--", lw=1)
ax.text(-0.45, 7112, "perfect foresight, a theoretical bound: 7,151.3 M EUR", color="#2e7d32", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels([m.replace("_", "\n") for m in d.model], fontsize=6.5)
ax.set_xlim(-0.5, len(d) - 0.5); ax.set_ylim(7100, 7620)
ax.set_ylabel("Settlement cost (M EUR)")
ax.set_title("Cost above the perfect-foresight bound, test period, realised prices", loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig6_cost_decomposition.png"); plt.close(fig)
print("figures written")
