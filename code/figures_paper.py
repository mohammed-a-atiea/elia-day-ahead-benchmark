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
os.makedirs(FIGURES, exist_ok=True)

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
