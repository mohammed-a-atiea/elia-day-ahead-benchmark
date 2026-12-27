"""Reconstruction diagnostic for the wind power-curve inverse, the counterpart of the PV audit.

The transformed target is v = ((P/C) * 1701 + 27) ** (1/3), i.e. the inverse of the cubic
P/C = (v**3 - 27) / 1701 on the low branch. This script takes the observed power, maps it through
the curve and back, and reports the residual, together with the count of observations that fall
outside the strict inverse domain and the treatment applied to each class:

  negative power            clipped to zero before the inverse (none in this record)
  zero power                the inverse returns the 3.0 m/s cut-in speed, by convention
  power above nameplate     no upper clip; the inverse extrapolates past 12.0 m/s instead of
                            pinning the observation to the rated speed

Writes results/wind_inverse_reconstruction.json.
"""
import json, os
import numpy as np, pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT
A = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
P = pd.to_numeric(A["wind_mw"], errors="coerce")
CAP = pd.to_numeric(A["cap_wind_total_mw"], errors="coerce")
m = P.notna() & CAP.notna() & (CAP > 0)
p = (P[m] / CAP[m]).values
n = int(p.size)
neg = int((p < 0).sum())
zero = int((p == 0).sum())
above = int((p > 1).sum())
pc = np.clip(p, 0.0, None)
v = (pc * 1701.0 + 27.0) ** (1.0 / 3.0)
back = (v ** 3 - 27.0) / 1701.0
res_mw = (back - pc) * CAP[m].values
out = dict(hours=n, negative_power_hours=neg, zero_power_hours=zero,
           above_nameplate_hours=above, above_nameplate_max_ratio=float(p.max()),
           inverse_max_speed_ms=float(v.max()), inverse_min_speed_ms=float(v.min()),
           residual_max_abs_mw=float(np.abs(res_mw).max()),
           residual_rmse_mw=float(np.sqrt(np.mean(res_mw ** 2))),
           residual_nonzero_hours=int((np.abs(res_mw) > 1e-6).sum()))
json.dump(out, open(f"{G}/results/wind_inverse_reconstruction.json", "w"), indent=1)
print(json.dumps(out, indent=1))
