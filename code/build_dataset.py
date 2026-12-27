"""Assemble the aligned Belgium hourly dataset from the Elia extract + ERA5 + capacity."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json
import numpy as np
import pandas as pd

if "--report-only" in sys.argv:
    # Rebuild the report from the shipped aligned file and extracts, without the raw
    # quarter-hourly Elia extracts. The three build-time facts that only the raw
    # source can establish (raw_nan_cells, imputed_hours, imputed_timestamps) are
    # carried over from the existing report; everything else is recomputed here.
    old = json.load(open(DATASET_REPORT)) if os.path.exists(DATASET_REPORT) else {}
    df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    report = {"rows": len(df), "start_utc": str(df.index.min()), "end_utc": str(df.index.max()),
              "missing_stamps": int(len(full) - len(df))}
    for k in ("raw_nan_cells", "imputed_hours", "imputed_timestamps"):
        report[k] = old[k]
    offshore_raw = df["wind_mw_raw"] - df["wind_onshore_mw"]
    neg = offshore_raw < 0
    report["negative_offshore_rows"] = int(neg.sum())
    report["negative_offshore_min_mw"] = round(float(offshore_raw[neg].min()), 1)
    report["negative_offshore_median_mw"] = round(float(offshore_raw[neg].median()), 1)
    report["wind_raw_min_mw"] = float(df["wind_mw_raw"].min())
    report["wind_clipped_min_mw"] = float(df["wind_mw"].min())
    cap = pd.read_csv(CAPACITY, index_col=0, parse_dates=True)
    cap.index = cap.index.tz_localize("UTC")
    cap = cap.rename(columns={"ods031": "cap_wind_total_mw", "ods032": "cap_pv_mw"})
    split = pd.read_csv(CAPACITY_SPLIT, index_col=0, parse_dates=True)
    split.index = split.index.tz_localize("UTC")
    split = split.rename(columns={"Onshore": "cap_wind_on_mw", "Offshore": "cap_wind_off_mw"})
    caps = cap.join(split)
    caps = caps.reindex(caps.index.union(df.index)).interpolate(
        method="time", limit_direction="both").reindex(df.index)
    report["capacity_first"] = {c: float(caps[c].iloc[0]) for c in caps.columns}
    report["capacity_last"] = {c: float(caps[c].iloc[-1]) for c in caps.columns}
    report["era5_nan_after_align"] = int(df[["era5_ws100_on", "era5_ws100_off"]].isna().sum().sum())
    report["output"] = os.path.relpath(ALIGNED, ROOT)
    report["cols"] = list(df.columns)
    report["target_summary"] = {
        c: {"min": float(df[c].min()), "max": float(df[c].max()),
            "mean": round(float(df[c].mean()), 2), "std": round(float(df[c].std()), 2)}
        for c in ["load_mw", "wind_mw", "pv_mw", "net_load_mw"]}
    json.dump(report, open(DATASET_REPORT, "w"), indent=2)
    print(json.dumps(report, indent=2))
    sys.exit(0)

SRC = raw("elia_solar_wind_load_hourly_2020-09-30_to_2026-10-25-6adbaf1d.csv")
OUT = ALIGNED

df = pd.read_csv(SRC, parse_dates=["datetime_utc"])
df = df.set_index("datetime_utc").sort_index()
if df.index.tz is None:
    df.index = df.index.tz_localize("UTC")
full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
assert len(full) == len(df), (len(full), len(df))
assert (full == df.index).all(), "grid not regular"
df = df.reindex(full)

report = {}
report["rows"] = len(df)
report["start_utc"] = str(df.index.min())
report["end_utc"] = str(df.index.max())
report["missing_stamps"] = int(len(full) - len(df))

# ---- explicit handling of gaps -------------------------------------------------
raw_nan = df.isna().sum().to_dict()
report["raw_nan_cells"] = {k: int(v) for k, v in raw_nan.items()}

imputed = pd.Series(False, index=df.index)
for c in ["load_mw", "wind_onshore_mw", "wind_offshore_mw", "pv_mw"]:
    m = df[c].isna()
    if m.any():
        imputed |= m
        df[c] = df[c].interpolate(method="time", limit_direction="both")
report["imputed_hours"] = int(imputed.sum())
report["imputed_timestamps"] = [str(t) for t in df.index[imputed]]

# ---- wind: negative offshore rows are Elia upscaling noise around zero ---------
neg = df["wind_offshore_mw"] < 0
report["negative_offshore_rows"] = int(neg.sum())
report["negative_offshore_min_mw"] = float(df.loc[neg, "wind_offshore_mw"].min())
report["negative_offshore_median_mw"] = float(df.loc[neg, "wind_offshore_mw"].median())
df["wind_offshore_raw_mw"] = df["wind_offshore_mw"]
df["wind_offshore_mw"] = df["wind_offshore_mw"].clip(lower=0.0)
df["wind_mw"] = df["wind_onshore_mw"] + df["wind_offshore_mw"]
df["wind_mw_raw"] = df["wind_onshore_mw"] + df["wind_offshore_raw_mw"]
report["wind_raw_min_mw"] = float(df["wind_mw_raw"].min())
report["wind_clipped_min_mw"] = float(df["wind_mw"].min())

# ---- installed capacity (monthly from Elia monitoredcapacity, interpolated) ----
cap = pd.read_csv(CAPACITY, index_col=0, parse_dates=True)
cap.index = cap.index.tz_localize("UTC")
cap = cap.rename(columns={"ods031": "cap_wind_total_mw", "ods032": "cap_pv_mw"})
split = pd.read_csv(CAPACITY_SPLIT, index_col=0, parse_dates=True)
split.index = split.index.tz_localize("UTC")
split = split.rename(columns={"Onshore": "cap_wind_on_mw", "Offshore": "cap_wind_off_mw"})
caps = cap.join(split)
caps = caps.reindex(caps.index.union(df.index)).interpolate(method="time", limit_direction="both").reindex(df.index)
for c in caps.columns:
    df[c] = caps[c].values
report["capacity_first"] = {c: float(caps[c].iloc[0]) for c in caps.columns}
report["capacity_last"] = {c: float(caps[c].iloc[-1]) for c in caps.columns}

# ---- ERA5 100 m wind speed, onshore point and offshore point -------------------
def era5(path):
    h = json.load(open(path))["hourly"]
    s = pd.Series(h["wind_speed_100m"], index=pd.to_datetime(h["time"], utc=True))
    return s.reindex(df.index).interpolate(limit_direction="both")

df["era5_ws100_on"] = era5(os.path.join(RAW, "era5_wind100m.json")).values
for tag in ["51.05_3.72", "50.85_4.35", "50.45_4.85", "51.2_5.5"]:
    df[f"era5_ws100_on_{tag}"] = era5(fos.path.join(RAW, "era5_on_{tag}.json")).values
df["era5_ws100_off"] = era5(os.path.join(RAW, "era5_wind100m_offshore.json")).values
report["era5_nan_after_align"] = int(df[["era5_ws100_on", "era5_ws100_off"]].isna().sum().sum())

# ---- local time features + solar geometry (Brussels local clock) --------------
loc = df.index.tz_convert("Europe/Brussels")
df["local_time"] = loc.strftime("%Y-%m-%d %H:%M")
df["hour_local"] = loc.hour
df["dow_local"] = loc.dayofweek
df["doy"] = loc.dayofyear

lat, lon = 50.5, 4.5

def clearsky(idx):
    """Haurwitz clear-sky GHI (W/m2) and cos(zenith) for a UTC DatetimeIndex."""
    utc = idx.tz_convert("UTC")
    doy = utc.dayofyear.values
    frac = (utc.hour.values + utc.minute.values / 60.0) / 24.0
    gamma = 2 * np.pi / 365.0 * (doy - 1 + (frac - 0.5))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))
    tst = (utc.hour.values * 60 + utc.minute.values) + eqtime + 4 * lon
    ha = np.deg2rad(tst / 4.0 - 180.0)
    cz = np.clip(np.sin(np.deg2rad(lat)) * np.sin(decl)
                 + np.cos(np.deg2rad(lat)) * np.cos(decl) * np.cos(ha), -1, 1)
    g = np.where(cz > 0.01, 1098.0 * cz * np.exp(-0.057 / np.maximum(cz, 1e-6)), 0.0)
    return cz, g

def poa(cidx, panel_az_deg=180.0):
    """Clear-sky plane-of-array irradiance for a 35-degree tilt (W/m2)."""
    cz, g = clearsky(cidx)
    zen = np.arccos(np.clip(cz, -1, 1))
    utc = cidx.tz_convert("UTC")
    doy = utc.dayofyear.values
    frac = (utc.hour.values + utc.minute.values / 60.0) / 24.0
    gamma = 2 * np.pi / 365.0 * (doy - 1 + (frac - 0.5))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))
    tst = (utc.hour.values * 60 + utc.minute.values) + eqtime + 4 * lon
    ha = np.deg2rad(tst / 4.0 - 180.0)
    num = np.sin(decl) - np.sin(np.deg2rad(lat)) * np.cos(zen)
    den = np.cos(np.deg2rad(lat)) * np.maximum(np.sin(zen), 1e-6)
    az = np.arccos(np.clip(num / np.maximum(den, 1e-9), -1, 1))
    az = np.where(ha > 0, 2 * np.pi - az, az)
    # Erbs et al. (1982) diffuse fraction, applied to the clear-sky GHI so that
    # direct + diffuse stay consistent with GHI at low sun elevation.
    kt = np.where(cz > 0.01, g / np.maximum(1367.0 * cz, 1e-6), 0.0)
    kt = np.clip(kt, 0.0, 1.0)
    kd = np.where(kt <= 0.22, 1.0 - 0.09 * kt,
                  np.where(kt <= 0.80,
                           0.9511 - 0.1604 * kt + 4.388 * kt ** 2
                           - 16.638 * kt ** 3 + 12.336 * kt ** 4,
                           0.165))
    dhi = np.where(cz > 0.01, kd * g, 0.0)
    dni = np.where(cz > 0.01, (g - dhi) / np.maximum(cz, 1e-6), 0.0)
    tilt = np.deg2rad(35.0); paz = np.deg2rad(panel_az_deg)
    cos_aoi = (np.cos(zen) * np.cos(tilt)
               + np.sin(zen) * np.sin(tilt) * np.cos(az - paz))
    return np.maximum(dni * np.maximum(cos_aoi, 0.0)
                      + dhi * (1 + np.cos(tilt)) / 2
                      + g * 0.2 * (1 - np.cos(tilt)) / 2, 0.0)

# instantaneous (hour-start) values, kept for reference
cz, g = clearsky(df.index)
df["cos_zenith"] = cz
df["ghi_clear_wm2"] = g

# hourly MEAN clear-sky GHI: Elia values are hourly averages, so the envelope must be too
fine = pd.date_range(df.index.min(), df.index.max() + pd.Timedelta(minutes=45), freq="15min", tz="UTC")
_, gf = clearsky(fine)
ghi_hour = pd.Series(gf, index=fine).resample("h").mean().reindex(df.index)
df["ghi_clear_hourly_wm2"] = ghi_hour.values
df["ghi_clear_hourly_wm2"] = df["ghi_clear_hourly_wm2"].fillna(df["ghi_clear_wm2"])
poa_fine = poa(fine)
df["poa_clear_hourly_wm2"] = pd.Series(poa_fine, index=fine).resample("h").mean().reindex(df.index).values
# fleet ceiling: best-oriented array at each hour across E / S / W 35-degree tilts and horizontal
alt = np.maximum.reduce([poa(fine, 90.0), poa(fine, 180.0), poa(fine, 270.0), gf])
df["poa_clear_max_hourly_wm2"] = pd.Series(alt, index=fine).resample("h").mean().reindex(df.index).values

# ---- net load ----------------------------------------------------------------
df["net_load_mw"] = df["load_mw"] - df["wind_mw"] - df["pv_mw"]

df = df.drop(columns=["wind_offshore_raw_mw"])
df.to_csv(OUT, float_format="%.3f")

report["output"] = os.path.relpath(OUT, ROOT)
report["cols"] = list(df.columns)
report["target_summary"] = {
    c: {"min": float(df[c].min()), "max": float(df[c].max()),
        "mean": round(float(df[c].mean()), 2), "std": round(float(df[c].std()), 2)}
    for c in ["load_mw", "wind_mw", "pv_mw", "net_load_mw"]}
json.dump(report, open(DATASET_REPORT, "w"), indent=2)
print(json.dumps(report, indent=2))
