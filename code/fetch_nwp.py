"""Re-issue the archived Open-Meteo previous-runs request and compare with the archive.

The archived response (data/extracts/weather_nwp.json) does not store the query string.
code/nwp_provenance.json reconstructs it from the response itself.  This script re-issues
that request, saves the fresh response, and reports the per-field agreement with the
archive, which is the check that the archive is the product it is claimed to be.

    python code/fetch_nwp.py                 # fetch and compare
    python code/fetch_nwp.py --compare-only  # compare a saved fresh response

No key is required.  Open-Meteo output is CC-BY 4.0, attribution to Open-Meteo.com and the
underlying ECMWF/ERA5 data.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROV = json.load(open(os.path.join(HERE, "nwp_provenance.json")))
ARCHIVE = os.path.join(ROOT, "data", "extracts", "weather_nwp.json")
FRESH = os.path.join(ROOT, "data", "extracts", "weather_nwp_reissued.json")


def fetch(url, out):
    with urllib.request.urlopen(url, timeout=180) as r:
        raw = r.read()
    open(out, "wb").write(raw)
    print("saved", out, len(raw), "bytes, sha256", hashlib.sha256(raw).hexdigest()[:16])
    return json.loads(raw)


def compare(arch, fresh):
    a, b = arch["hourly"], fresh["hourly"]
    A = pd.DataFrame({k: v for k, v in a.items() if k != "time"},
                     index=pd.to_datetime(a["time"], utc=True))
    B = pd.DataFrame({k: v for k, v in b.items() if k != "time"},
                     index=pd.to_datetime(b["time"], utc=True))
    B = B.reindex(A.index)
    print(f"archive {len(A)} steps {A.index[0]} to {A.index[-1]}")
    print(f"fresh   {len(B)} steps")
    worst = 0.0
    for c in A.columns:
        x, y = A[c].astype(float), B[c].astype(float)
        m = x.notna() & y.notna()
        if not m.any():
            print(f"{c:42s} no overlap")
            continue
        d = (x[m] - y[m])
        worst = max(worst, float(d.abs().max()))
        print(f"{c:42s} n={int(m.sum()):6d} max|d|={d.abs().max():8.3f} "
              f"mean d={d.mean():8.3f} identical={bool((d.abs() < 1e-9).all())}")
    print(f"elevation: archived {arch['elevation']} m, fresh {fresh['elevation']} m")
    print(f"largest absolute difference over all fields: {worst:.3f}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--url", default=PROV["request_url"])
    args = ap.parse_args()
    arch = json.load(open(ARCHIVE))
    if args.compare_only:
        fresh = json.load(open(FRESH))
    else:
        fresh = fetch(args.url, FRESH)
    compare(arch, fresh)


if __name__ == "__main__":
    main()
