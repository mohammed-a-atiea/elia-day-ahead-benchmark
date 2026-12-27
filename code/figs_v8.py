import os
"""Four feasibility figures at the gate-closure origin, each a single quantity against matched-time capacity.

fig8a  photovoltaic output against the clear-sky ceiling, hourly, with the exceeded-ceiling hours marked
fig8b  wind output against the installed capacity at that hour
fig8c  hourly net-load ramp distribution with the ramp-hour threshold marked
fig8d  within-hour wind variability, native 15-minute data, with the fitted exponential and its parameters
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = _ROOT

G = G
OUT = f"{G}/manuscript/figures"
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(f"{G}/data/elia_aligned_hourly.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
T0, T1 = pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2026-10-25 23:00", tz="UTC")
d = df[(df.index >= T0) & (df.index <= T1)]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160})

# a: PV against the clear-sky ceiling
env = (d.cap_pv_mw * d.poa_clear_max_hourly_wm2 / 1000.0)
day = env >= 100
r = d.pv_mw[day] / env[day]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.hist(r, bins=80, color="#3b6ea5", alpha=0.85)
ax.axvline(1.0, color="crimson", lw=1.2, ls="--", label="clear-sky ceiling")
ax.set_xlabel("photovoltaic output / clear-sky ceiling, hours with ceiling above 100 MW")
ax.set_ylabel("hours")
ax.set_title("(a) Photovoltaic output against the clear-sky ceiling", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8a_pv_ceiling.png"); plt.close(fig)
print("a: hours above ceiling", int((r > 1).sum()), "of", int(day.sum()), "median ratio %.3f" % r.median())

# b: wind against matched-time capacity
rw = d.wind_mw / d.cap_wind_total_mw
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.hist(rw, bins=80, color="#2f7d5d", alpha=0.85)
ax.axvline(rw.max(), color="crimson", lw=1.2, ls="--", label="maximum %.3f" % rw.max())
ax.set_xlabel("wind output / installed capacity at that hour")
ax.set_ylabel("hours")
ax.set_title("(b) Wind output against matched-time capacity", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8b_wind_capacity.png"); plt.close(fig)
print("b: max ratio %.4f, hours above 0.95: %d" % (rw.max(), int((rw > 0.95).sum())))

# c: net-load ramp distribution
ramp = d.net_load_mw.diff().abs().dropna()
thr = ramp.quantile(0.80)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.hist(ramp, bins=100, color="#8a6d3b", alpha=0.85)
ax.axvline(thr, color="crimson", lw=1.2, ls="--", label="ramp-hour threshold %.0f MW/h" % thr)
ax.set_xlabel("absolute hourly change in net load, MW")
ax.set_ylabel("hours")
ax.set_title("(a) Net-load ramps and the ramp-hour threshold", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8c_netload_ramp.png"); plt.close(fig)
print("c: threshold %.1f, p99 %.1f, max %.1f" % (thr, ramp.quantile(0.99), ramp.max()))

# d: within-hour wind variability
w = pd.read_csv(f"{G}/data/quarter_hourly/wind_q.csv", encoding="utf-8-sig", sep=";")
w["datetime"] = pd.to_datetime(w["datetime"], utc=True)
on = w[w.offshoreonshore == "Onshore"].groupby("datetime").measured.sum()
off = w[w.offshoreonshore == "Offshore"].groupby("datetime").measured.sum().clip(lower=0.0)
tot = on.add(off, fill_value=0.0).sort_index()
tot = tot[(tot.index >= T0) & (tot.index <= T1 + pd.Timedelta(minutes=45))]
sd = tot.groupby(tot.index.floor("h")).std().dropna()
m, s_ = sd.mean(), sd.std()
lam = 1.0 / m
x = np.linspace(0, np.percentile(sd, 99.5), 300)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.hist(sd, bins=80, density=True, color="#6b5b95", alpha=0.75, label="within-hour sd")
ax.plot(x, lam * np.exp(-lam * x), color="crimson", lw=1.4,
        label="exponential, mean %.1f MW" % m)
ax.set_xlabel("within-hour standard deviation of wind output, MW")
ax.set_ylabel("density")
ax.set_title("(b) Intra-hour wind variability", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8d_wind_variability.png"); plt.close(fig)
print("d: mean %.2f sd %.2f skew %.2f kurt %.2f" % (m, s_, sd.skew(), sd.kurt()))
