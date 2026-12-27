"""Physical feasibility screen on the assembled dataset."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json
import numpy as np
import pandas as pd

df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
out = {}

# ---- PV vs clear-sky envelope ------------------------------------------------
env_pv = df["cap_pv_mw"] * df["poa_clear_max_hourly_wm2"] / 1000.0
day = env_pv > 0
out["pv_hours_daylight"] = int(day.sum())
out["pv_hours_daylight_env_ge_100mw"] = int((env_pv >= 100).sum())
out["pv_hours_above_envelope_all_daylight"] = int((df["pv_mw"] > env_pv)[day].sum())
out["pv_hours_above_envelope_env_ge_100mw"] = int((df["pv_mw"] > env_pv)[env_pv >= 100].sum())
r = (df["pv_mw"] / env_pv)[env_pv >= 100]
out["pv_max_ratio_env_ge_100mw"] = round(float(r.max()), 3)
out["pv_p999_ratio_env_ge_100mw"] = round(float(r.quantile(0.999)), 3)
out["pv_max_mw"] = float(df["pv_mw"].max())
out["pv_capacity_last_mw"] = float(df["cap_pv_mw"].iloc[-1])
out["pv_max_fraction_of_capacity"] = round(float((df["pv_mw"] / df["cap_pv_mw"]).max()), 3)

# the index-domain screen of Section 5.5: the same ratio read at the 1 MW threshold that the
# clear-sky representation uses, before and after the clip at 1.2
env_pos = env_pv > 1.0
_idx = (df["pv_mw"] / env_pv)[env_pos]
out["pv_index_exceedances_env_gt_1mw"] = int((_idx > 1.0).sum())
out["pv_index_clipped_at_1p2_env_gt_1mw"] = int((_idx > 1.2).sum())
out["pv_index_max_env_gt_1mw"] = round(float(_idx.max()), 1)

# the back-transformation of Section 5.2: realised index, clipped to [0, 1.2], times the envelope,
# and where the reconstruction error comes from
_rec_idx = (df["pv_mw"] / env_pv).clip(lower=0.0, upper=1.2)
_rec = _rec_idx * env_pv
_err = (df["pv_mw"] - _rec)[day]
_sse = float(np.sum(_err ** 2))
_clip = day & (env_pv > 1.0) & ((df["pv_mw"] / env_pv) > 1.2)
_sub = day & (env_pv <= 1.0)
out["pv_recon_rmse_daylight_mw"] = round(float(np.sqrt(_sse / int(day.sum()))), 2)
out["pv_recon_hours_clipped"] = int(_clip.sum())
out["pv_recon_hours_below_1mw"] = int(_sub.sum())
out["pv_recon_hours_exact"] = int((day & ~_clip & ~_sub).sum())
out["pv_recon_share_sse_clipped"] = round(float(np.sum(_err[_clip] ** 2) / _sse), 3)
out["pv_recon_share_sse_below_1mw"] = round(float(np.sum(_err[_sub] ** 2) / _sse), 3)
out["pv_hours_env_gt_1mw"] = int(env_pos.sum())


def power_curve(v):
    v = np.asarray(v, float)
    o = np.zeros_like(v)
    a = (v >= 3) & (v < 12)
    o[a] = (v[a] ** 3 - 27) / (1728 - 27)
    o[(v >= 12) & (v < 25)] = 1.0
    return o


def expected_curve(v, rel_sd=0.25, n=13):
    """E[f(V)] for an hourly MEAN wind speed, integrating the nonlinear power curve
    over intra-hour variability (normal, sigma = rel_sd * mean). Jensen correction."""
    v = np.asarray(v, float)
    sd = np.maximum(rel_sd * v, 0.3)
    z = np.linspace(-2.5, 2.5, n)
    w = np.exp(-0.5 * z ** 2); w /= w.sum()
    vals = np.stack([power_curve(np.maximum(v + sd * zi, 0.0)) for zi in z], axis=1)
    return vals @ w

on_cols = ["era5_ws100_on_51.05_3.72", "era5_ws100_on_50.85_4.35",
           "era5_ws100_on_50.45_4.85", "era5_ws100_on_51.2_5.5"]
on_curve = np.mean([expected_curve(df[c]) for c in on_cols], axis=0)
env_w = df["cap_wind_on_mw"] * on_curve + df["cap_wind_off_mw"] * expected_curve(df["era5_ws100_off"])
out["wind_hours"] = int(len(df))
out["wind_hours_env_ge_100mw"] = int((env_w >= 100).sum())
out["wind_hours_above_curve_all"] = int((df["wind_mw"] > env_w).sum())
out["wind_hours_above_curve_env_ge_100mw"] = int((df["wind_mw"] > env_w)[env_w >= 100].sum())
out["wind_pct_above_curve_env_ge_100mw"] = round(100 * (df["wind_mw"] > env_w)[env_w >= 100].mean(), 2)
rw = (df["wind_mw"] / env_w)[env_w >= 100]
out["wind_max_ratio_env_ge_100mw"] = round(float(rw.max()), 3)
out["wind_hours_above_curve_1_5x"] = int((rw > 1.5).sum())
out["wind_hours_above_curve_2x"] = int((rw > 2.0).sum())
out["wind_corr_obs_vs_curve"] = round(float(np.corrcoef(df["wind_mw"], env_w)[0, 1]), 3)
out["wind_hours_above_installed_capacity"] = int((df["wind_mw"] > df["cap_wind_total_mw"]).sum())
out["wind_max_mw"] = float(df["wind_mw"].max())
out["wind_capacity_last_mw"] = float(df["cap_wind_total_mw"].iloc[-1])
out["wind_max_fraction_of_capacity"] = round(float((df["wind_mw"] / df["cap_wind_total_mw"]).max()), 3)

# ---- net-load ramp ----------------------------------------------------------
ramp = df["net_load_mw"].diff().dropna()
out["net_load_ramp"] = {
    "n": int(len(ramp)), "std": round(float(ramp.std()), 1),
    **{f"p{q}": round(float(ramp.quantile(q / 100)), 1) for q in [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]},
    "min": round(float(ramp.min()), 1), "max": round(float(ramp.max()), 1),
    "abs_p95": round(float(ramp.abs().quantile(0.95)), 1),
    "abs_p99": round(float(ramp.abs().quantile(0.99)), 1),
    "gt500": int((ramp.abs() > 500).sum()), "gt1000": int((ramp.abs() > 1000).sum()),
    "gt2000": int((ramp.abs() > 2000).sum()),
}
pd.DataFrame({"env_wind_mw": env_w}, index=df.index).to_csv(os.path.join(RESULTS, "env_wind.csv"))
json.dump(out, open(os.path.join(RESULTS, "feasibility.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
