"""Day-ahead price for the Belgian bidding zone: fetch, validate, cache, and expose as one parameter.

The settlement code consumes a price that is either a scalar (the documented constant, the fallback)
or an hourly array aligned to the index being settled. Both are returned by rate(), so swapping the
constant for a realised series is one substitution and a re-run, not a rebuild.

Usage:
    python da_price.py --stub                 # exercise the whole path without a key
    python da_price.py --token <ENTSOE_TOKEN> # fetch, validate and cache the real series
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import argparse, json, os, sys, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd

API = "https://web-api.tp.entsoe.eu/api"
AREA = "10YBE----------2"            # Belgian bidding zone
CACHE = DA_PRICE
CONSTANT = 80.0                       # EUR/MWh, the documented fallback
NS = {"ns": "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"}


def fetch_entsoe(token, start, end, area=AREA, cache=CACHE, timeout=60):
    """Fetch the day-ahead prices for [start, end) and cache them as JSON. Returns a Series."""
    q = dict(securityToken=token, documentType="A44", in_Domain=area, out_Domain=area,
             periodStart=start.strftime("%Y%m%d%H%M"), periodEnd=end.strftime("%Y%m%d%H%M"))
    url = API + "?" + urllib.parse.urlencode(q)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        raw = r.read()
    root = ET.fromstring(raw)
    if root.tag.endswith("Acknowledgement_MarketDocument"):
        reason = root.findtext(".//ns:text", default="no reason given", namespaces=NS)
        raise RuntimeError(f"ENTSO-E returned an acknowledgement instead of data: {reason}")
    out = {}
    for ts in root.findall(".//ns:TimeSeries", NS):
        for period in ts.findall("ns:Period", NS):
            start_txt = period.findtext("ns:timeInterval/ns:start", namespaces=NS)
            res = period.findtext("ns:timeInterval/ns:resolution", namespaces=NS) or "PT60M"
            step = pd.Timedelta(minutes=15) if res == "PT15M" else pd.Timedelta(hours=1)
            t0 = pd.Timestamp(start_txt)
            for pt in period.findall("ns:Point", NS):
                pos = int(pt.findtext("ns:position", namespaces=NS))
                price = float(pt.findtext("ns:price.amount", namespaces=NS))
                out[t0 + (pos - 1) * step] = price
    s = pd.Series(out).sort_index()
    s.index = pd.to_datetime(s.index, utc=True)
    s = s[~s.index.duplicated()]
    s.to_json(cache)
    return s


def validate(s, index, label="day-ahead series"):
    """Check coverage and plausibility against the window that will actually be settled."""
    """Check coverage, ordering and plausibility. Returns a dict; raises on a fatal problem."""
    idx = pd.DatetimeIndex(index)
    if s is None or len(s) == 0:
        raise ValueError(f"{label}: empty")
    if not s.index.is_monotonic_increasing:
        raise ValueError(f"{label}: index is not sorted")
    dup = int(s.index.duplicated().sum())
    hourly = s.resample("h").mean()
    cover = hourly.reindex(idx)
    missing = int(cover.isna().sum())
    got = cover.dropna()
    report = dict(rows=int(len(s)), first=str(s.index.min()), last=str(s.index.max()),
                  duplicated=dup, hours_requested=int(len(idx)), hours_missing=missing,
                  coverage_pct=round(100 * (1 - missing / max(len(idx), 1)), 2),
                  window_min=float(got.min()), window_max=float(got.max()),
                  window_mean=float(got.mean()), negative_hours=int((got < 0).sum()))
    if missing:
        report["first_missing"] = str(cover[cover.isna()].index.min())
    if report["window_max"] > 5000 or report["window_min"] < -5000:
        raise ValueError(f"{label}: implausible price range {report['window_min']}..{report['window_max']} EUR/MWh")
    if missing > max(5, 0.005 * len(idx)):
        raise ValueError(f"{label}: {missing} of {len(idx)} hours have no day-ahead price, first gap "
                         f"{report.get('first_missing')}; restrict the window to the covered period or "
                         f"pass allow_missing=True")
    return report


def stub_series(index):
    """A synthetic series with the right shape, for exercising the path without a key."""
    idx = pd.DatetimeIndex(index)
    h = idx.tz_convert("Europe/Brussels").hour.values
    base = 70.0 + 25.0 * np.sin((h - 7) / 24 * 2 * np.pi)
    return pd.Series(base, index=idx)


def rate(index, token=None, constant=CONSTANT, cache=CACHE, validate_it=True, allow_missing=False):
    """Return the day-ahead price aligned to index: an hourly array, or the scalar constant."""
    idx = pd.DatetimeIndex(index)
    if token:
        s = fetch_entsoe(token, idx.min(), idx.max() + pd.Timedelta(hours=1))
        if validate_it:
            rep = validate(s, idx)
            print("day-ahead validation:", json.dumps(rep), flush=True)
        return s.resample("h").mean().reindex(idx).values
    if os.path.exists(cache):
        s = pd.read_json(cache, typ="series")
        s.index = pd.to_datetime(s.index, utc=True)
        rep = validate(s, idx)
        if validate_it:
            print("day-ahead cache validation:", json.dumps(rep), flush=True)
        return s.resample("h").mean().reindex(idx).values
    return constant


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", default=None)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--start", default="2025-10-01")
    ap.add_argument("--end", default="2026-10-25")
    a = ap.parse_args()
    idx = pd.date_range(a.start, a.end, freq="h", tz="UTC")
    if a.stub:
        s = stub_series(idx)
        print("stub validation:", json.dumps(validate(s, idx, "stub series")))
        print("stub mean %.2f EUR/MWh, and rate() returns an array of shape %s"
              % (s.mean(), np.shape(rate(idx, token=None, cache="/nonexistent"))))
    elif a.token:
        s = fetch_entsoe(a.token, pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC"))
        print("real validation:", json.dumps(validate(s, idx)))
    else:
        print("no token and no cache: settlement falls back to the constant of %.1f EUR/MWh"
              % rate(idx))
