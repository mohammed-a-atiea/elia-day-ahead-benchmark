"""PV module-temperature and clipping adjustment, direct irradiance model, NWP missing-hour sensitivity."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
z = np.load(os.path.join(RESULTS, "baselines2_preds.npz"))
idx = pd.to_datetime(z["idx"], utc=True)
cap = df["cap_pv_mw"].reindex(idx).values

# ---- 1. module temperature and inverter clipping on the NWP-driven PV model ----
h = json.load(open(NWP))["hourly"]
W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                 index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
raw_nan = W["temperature_2m_previous_day1"].isna()
W = W.interpolate(limit_direction="both")
T = W["temperature_2m_previous_day1"].reindex(idx).values
G = W["shortwave_radiation_previous_day1"].reindex(idx).values
ytrue = z["short_nwp|pv_mw|y"]
base = z["short_nwp|pv_mw|Ridge"]
Tcell = T + (G/800.0)*(45.0-20.0)                      # NOCT 45 C
derate = 1.0 + (-0.004)*(Tcell - 25.0)                  # -0.4 %/K
adj = np.maximum(base*derate, 0.0)
clip = np.minimum(adj, cap)
print("PV, NWP model, all test hours")
for nm, p in [("raw back-mapped", base), ("temperature derate", adj), ("derate + clipping", clip)]:
    print(f"  {nm:22s} RMSE {np.sqrt(np.mean((ytrue-p)**2)):7.1f}  MAE {np.mean(np.abs(ytrue-p)):6.1f}")

# ---- 2. direct irradiance-driven model (no clear-sky index) -------------------
tr = df.index <= pd.Timestamp("2024-09-30 23:59:59", tz="UTC")
a = float(np.sum((df.loc[tr,"pv_mw"]*df.loc[tr,"cap_pv_mw"]*0)/1) or 0)
Gtr = W["shortwave_radiation_previous_day1"][tr].reindex(df.index[tr])
num = np.nansum(df.loc[tr,"pv_mw"].values * Gtr.values)
den = np.nansum((Gtr.values)**2)
coef = num/den
direct = np.clip(coef*G, 0, cap)
print(f"  direct irradiance model  RMSE {np.sqrt(np.mean((ytrue-direct)**2)):7.1f}  MAE {np.mean(np.abs(ytrue-direct)):6.1f}  (coefficient {coef:.3f} MW per W/m2)")

# ---- 3. NWP missing hours ----------------------------------------------------
missing = raw_nan[raw_nan].index
missing_test = missing[(missing >= idx.min()) & (missing <= idx.max())]
print(f"\nNWP hours interpolated in the archive: {len(missing)}; of these in the test block: {len(missing_test)}")
keep = ~np.isin(idx, missing_test)
for tgt in ["load_mw","wind_mw","pv_mw"]:
    y = z[f"short_nwp|{tgt}|y"]; p = z[f"short_nwp|{tgt}|Ridge"]
    print(f"  {tgt:8s} all hours {np.sqrt(np.mean((y-p)**2)):7.1f} | excluding interpolated hours {np.sqrt(np.mean((y[keep]-p[keep])**2)):7.1f} | hours dropped {int((~keep).sum())}")
