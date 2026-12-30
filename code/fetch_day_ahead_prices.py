"""Day-ahead prices from the ENTSO-E Transparency Platform, fetched rather than redistributed.

The settlement path reads three files that this repository does not ship:

    data/drive_b.csv          the 2025 export, one row per market time unit
    data/drive_a.csv          the 2026 export, the same layout
    data/da_entsoe_be.json    hourly means of the same series, keyed by epoch milliseconds

They hold the day-ahead prices of the Belgian bidding zone: document A44 of the ENTSO-E
Transparency Platform, published under Article 12.1(d) of Regulation (EU) 543/2013. The prices
belong to the power exchange that publishes them and they are not on ENTSO-E's list of data
available for free re-use, so they are third-party data that this repository cannot license and
does not redistribute; see NOTICE. Anyone reproducing the settlement tables obtains them here,
under the Transparency Platform's own terms.

Usage: ENTSOE_TOKEN=<token> python3 code/fetch_day_ahead_prices.py

The token is the Transparency Platform web API security token, from the account page. It is read
from the environment and never written to disk.

Export parameters, as the platform's export was set when the shipped files were built:

    document      A44, day-ahead prices
    area          BZN|BE, the Belgian bidding zone, EIC 10YBE----------2
    resolution    PT15M, the market time unit of the SDAC day-ahead auction
    time zone     UTC, each row stamped with the start of its interval
    columns       MTU (UTC), Area, Sequence, Day-ahead Price (EUR/MWh), and the two intraday
                  columns the platform prints empty

The two windows are the ones the shipped files covered. The 2026 export ends where it was taken,
on 26 December 2026 at 23:00 UTC, so a later run returns more hours than the file the paper was
built on; the settlement tables read only the test block, which ends on 25 October 2026, and the
hourly file is keyed by timestamp, so extra hours at the end change nothing downstream.
"""
import csv, json, os, sys, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

API = "https://web-api.tp.entsoe.eu/api"
AREA_EIC = "10YBE----------2"
AREA_LABEL = "BZN|BE"

# (path, period start, period end) exactly as the shipped files cover them
WINDOWS = [
    (os.path.join(DATA, "drive_b.csv"), "2025-01-01 00:00", "2026-01-01 00:00"),
    (os.path.join(DATA, "drive_a.csv"), "2026-01-01 00:00", "2026-12-26 23:00"),
]
HOURLY = os.path.join(DATA, "da_entsoe_be.json")

COLUMNS = ["MTU (UTC)", "Area", "Sequence", "Day-ahead Price (EUR/MWh)",
           "Intraday Period (UTC)", "Intraday Price (EUR/MWh)"]
RESOLUTION_MINUTES = {"PT15M": 15, "PT30M": 30, "PT60M": 60, "PT1H": 60}


def fetch(start, end, token):
    """Return {timestamp: price} for one window, a year at a time."""
    out = {}
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC")
    while lo < hi:
        chunk_end = min(lo + pd.DateOffset(years=1), hi)
        query = urllib.parse.urlencode({
            "securityToken": token,
            "documentType": "A44",
            "in_Domain": AREA_EIC,
            "out_Domain": AREA_EIC,
            "periodStart": lo.strftime("%Y%m%d%H%M"),
            "periodEnd": chunk_end.strftime("%Y%m%d%H%M"),
        })
        with urllib.request.urlopen(f"{API}?{query}", timeout=120) as response:
            body = response.read()
        if b"<Acknowledgement_MarketDocument" in body:
            reason = ET.fromstring(body).findtext(".//{*}text") or "no reason given"
            raise SystemExit(f"the platform refused {lo:%Y-%m-%d}: {reason}")
        out.update(parse(body))
        print(f"  {lo:%Y-%m-%d} to {chunk_end:%Y-%m-%d}: {len(out)} market time units so far")
        lo = chunk_end
    return out


def parse(body):
    """Parse an A44 Publication_MarketDocument into {timestamp: price}."""
    root = ET.fromstring(body)
    rows = {}
    for series in root.iter():
        if not series.tag.endswith("TimeSeries"):
            continue
        for period in series:
            if not period.tag.endswith("Period"):
                continue
            fields = {child.tag.split("}")[-1]: child for child in period}
            if "timeInterval" not in fields:
                continue
            interval = {child.tag.split("}")[-1]: child.text
                        for child in fields["timeInterval"]}
            start = pd.Timestamp(interval["start"])
            minutes = RESOLUTION_MINUTES[fields["resolution"].text.strip()]
            for point in period:
                if not point.tag.endswith("Point"):
                    continue
                cells = {child.tag.split("}")[-1]: child.text for child in point}
                ts = start + pd.Timedelta(minutes=minutes * (int(cells["position"]) - 1))
                rows[ts] = round(float(cells["price.amount"]), 2)
    return rows


def write_csv(path, series):
    """Write the platform's export layout: every field quoted, LF line endings, two decimals."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(COLUMNS)
        for ts, price in series.items():
            end = ts + pd.Timedelta(minutes=15)
            writer.writerow([f"{ts:%d/%m/%Y %H:%M:%S} - {end:%d/%m/%Y %H:%M:%S}",
                             AREA_LABEL, "Without Sequence", f"{price:.2f}", "", ""])


def main():
    token = os.environ.get("ENTSOE_TOKEN")
    if not token:
        raise SystemExit("set ENTSOE_TOKEN to the Transparency Platform web API security token")

    fetched = {}
    for path, start, end in WINDOWS:
        print(f"{os.path.basename(path)}: document A44, {AREA_LABEL}, {start} to {end}")
        rows = fetch(start, end, token)
        series = pd.Series(rows).sort_index()
        series = series[~series.index.duplicated()]
        series.index.name = "ts"
        write_csv(path, series)
        print(f"  wrote {len(series)} market time units to {os.path.relpath(path, ROOT)}")
        fetched[path] = series

    all_units = pd.concat(fetched.values())
    all_units = all_units[~all_units.index.duplicated()].sort_index()
    hourly = all_units.resample("h").mean()
    payload = {str(int(ts.timestamp() * 1000)):
               (None if pd.isna(value) else round(float(value), 4))
               for ts, value in hourly.items()}
    with open(HOURLY, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    print(f"wrote {len(payload)} hourly means to {os.path.relpath(HOURLY, ROOT)}")
    print("next: code/spread_regimes.py, code/settlement_gate.py and code/settle_boosting.py "
          "read these three files")


if __name__ == "__main__":
    main()
