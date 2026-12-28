"""Elia's own day-ahead forecast as an operational reference arm.

Fetches the operator's published day-ahead forecast for the three targets from Elia's
open-data API, aggregates the quarter-hourly values to the hourly mean exactly as the
measured series were aggregated, verifies that aggregation against the assembled
hourly file, and writes results/preds_clean_elia.csv in the shape the prediction
files have.

Vintages, as published by Elia:
  wind   ods031, dayahead11hforecast, the sum of the five series (Offshore/Federal/Elia,
         Onshore/Flanders/Dso, Onshore/Flanders/Elia, Onshore/Wallonia/Dso,
         Onshore/Wallonia/Elia). 11:00 D-1 vintage: issued at the instant the last interval the models read completes.
  solar  ods032, dayahead11hforecast, region Belgium. Same vintage.
  load   ods001, dayaheadforecast. 18:00 D-1 vintage, six hours later than our gate,
         so it is the conservative reference and is reported as such.

The raw pulls are cached under data/raw/elia_forecast/ so a rerun needs no network.
Usage: python3 code/build_elia_reference.py
"""
import os, sys, urllib.parse, urllib.request
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "raw", "elia_forecast")
RES = os.path.join(ROOT, "results")
os.makedirs(CACHE, exist_ok=True)

BASE = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets/%s/exports/csv"
START, END = "2020-09-30", "2026-10-26"
WIND = [("Offshore", "Federal", "Elia"), ("Onshore", "Flanders", "Dso"), ("Onshore", "Flanders", "Elia"),
        ("Onshore", "Wallonia", "Dso"), ("Onshore", "Wallonia", "Elia")]


def fetch(dataset, select, where, name):
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return pd.read_csv(path)
    query = urllib.parse.urlencode({"delimiter": ",", "select": select, "where": where})
    url = (BASE % dataset) + "?" + query
    try:
        with urllib.request.urlopen(url, timeout=600) as r:
            blob = r.read()
    except Exception as exc:
        raise SystemExit(
            "data/raw/elia_forecast/%s is absent and the Elia API could not be reached (%s).\n"
            "The operator reference is built from the cached Elia pulls, which this archive ships;\n"
            "nothing else in the pipeline needs the network. Restore the file, or fetch it from\n"
            "the Elia open-data API and save the CSV response at data/raw/elia_forecast/%s:\n"
            "  dataset %s, select \"%s\", where \"%s\"\n"
            % (name, exc, name, dataset, select, where))
    open(path, "wb").write(blob)
    print("fetched", name, len(blob), "bytes", flush=True)
    return pd.read_csv(path)


def hourly(df, col):
    s = df.set_index(pd.to_datetime(df["datetime"], utc=True))[col].sort_index()
    return s.resample("h").mean()


# ---- wind: sum of the five published series, quarter-hourly, then hourly mean ----
parts = []
for off, reg, grid in WIND:
    where = (f"datetime>='{START}' and datetime<'{END}' and offshoreonshore='{off}' "
             f"and region='{reg}' and gridconnectiontype='{grid}'")
    d = fetch("ods031", "datetime,dayahead11hforecast", where, f"ods031_{off}_{reg}_{grid}.csv")
    parts.append(hourly(d, "dayahead11hforecast").rename(f"{off}_{reg}_{grid}"))
W = pd.concat(parts, axis=1)
f_wind = W.sum(axis=1, min_count=len(parts))

# ---- solar: region Belgium, 11:00 D-1 vintage ------------------------------------
d = fetch("ods032", "datetime,dayahead11hforecast",
          f"datetime>='{START}' and datetime<'{END}' and region='Belgium'", "ods032_Belgium.csv")
f_pv = hourly(d, "dayahead11hforecast")

# ---- load: dayaheadforecast, 18:00 D-1 vintage -----------------------------------
d = fetch("ods001", "datetime,totalload,dayaheadforecast", f"datetime>='{START}' and datetime<'{END}'",
          "ods001_load.csv")
f_load = hourly(d, "dayaheadforecast")
m_load = hourly(d, "totalload")

# ---- verification: the same aggregation applied to the measured quarter-hours -----
al = pd.read_csv(os.path.join(DATA, "elia_aligned_hourly.csv"), index_col=0, parse_dates=True)
al.index = pd.to_datetime(al.index, utc=True)
check = pd.concat([al["load_mw"], m_load.rename("q")], axis=1).dropna()
print("VERIFY load: hours", len(check), "max abs diff %.4f" % (check.load_mw - check.q).abs().max())

q = pd.read_csv(os.path.join(DATA, "quarter_hourly", "pv_q.csv"), sep=";", parse_dates=["datetime"])
q["datetime"] = pd.to_datetime(q["datetime"], utc=True)
h = q.set_index("datetime")["measured"].resample("h").mean()
c = pd.concat([al["pv_mw"], h.rename("q")], axis=1).dropna()
print("VERIFY pv:   hours", len(c), "max abs diff %.4f" % (c.pv_mw - c.q).abs().max())

q = pd.read_csv(os.path.join(DATA, "quarter_hourly", "wind_q.csv"), sep=";", parse_dates=["datetime"])
q["datetime"] = pd.to_datetime(q["datetime"], utc=True)
p = q.pivot_table(index="datetime", columns="offshoreonshore", values="measured", aggfunc="sum").resample("h").mean()
c = pd.concat([al["wind_onshore_mw"], p["Onshore"].rename("q")], axis=1).dropna()
print("VERIFY wind onshore: hours", len(c), "max abs diff %.4f" % (c.wind_onshore_mw - c.q).abs().max())
c = pd.concat([al["wind_offshore_mw"], p["Offshore"].clip(lower=0.0).rename("q")], axis=1).dropna()
print("VERIFY wind offshore, clipped at zero as the assembled file does: hours", len(c),
      "max abs diff %.4f" % (c.wind_offshore_mw - c.q).abs().max())

# ---- write the reference arm on the test block -----------------------------------
# rows are taken from the pipeline's own prediction file, so the reference arm is scored on
# exactly the hours the other models are scored on, in the same order
ref = pd.read_csv(os.path.join(RES, "preds_clean_load.csv"), usecols=["ts", "delivery_day"])
out = pd.DataFrame({"ts": pd.to_datetime(ref.ts, utc=True), "delivery_day": ref.delivery_day.values})
idx = pd.DatetimeIndex(out.ts)
out["y_load"] = al["load_mw"].reindex(idx).values
out["y_wind"] = al["wind_mw"].reindex(idx).values
out["y_pv"] = al["pv_mw"].reindex(idx).values
out["y_net"] = out.y_load - out.y_wind - out.y_pv
for name, series in (("load", f_load), ("wind", f_wind), ("pv", f_pv)):
    out[f"elia|{name}"] = series.reindex(pd.DatetimeIndex(out.ts)).values
print("test hours", len(out), "missing elia values", {c: int(out[c].isna().sum()) for c in
      ("elia|load", "elia|wind", "elia|pv")})
for name in ("load", "wind", "pv"):
    y, p = out[f"y_{name}"].values, out[f"elia|{name}"].values
    m = ~np.isnan(p)
    print("elia %-4s RMSE %.1f  MAE %.1f  bias %.1f  n %d" %
          (name, np.sqrt(np.mean((y[m] - p[m]) ** 2)), np.mean(np.abs(y[m] - p[m])),
           np.mean(p[m] - y[m]), m.sum()))
out.to_csv(os.path.join(RES, "preds_clean_elia.csv"), index=False)
print("wrote results/preds_clean_elia.csv", out.shape)
