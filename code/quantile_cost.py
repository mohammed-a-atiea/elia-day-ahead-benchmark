"""Cost-aware quantile forecasting of net load, settled on the complete metric."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import json
import numpy as np
import da_price
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

H, C_DA = 24, 80.0
df = pd.read_csv(ALIGNED, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
rep = json.load(open(DATASET_REPORT))
imputed = set(pd.to_datetime(rep["imputed_timestamps"], utc=True))

h = json.load(open(NWP))["hourly"]
W = pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                 index=pd.to_datetime(h["time"], utc=True)).reindex(df.index)
W = W.drop(columns=[c for c in W.columns if W[c].isna().all()])
for c in W.columns:
    W[c] = W[c].interpolate(limit_direction="both")
rad = np.deg2rad(W["wind_direction_100m_previous_day1"])
W["u100"] = -W["wind_speed_100m_previous_day1"] * np.sin(rad)
W["v100"] = -W["wind_speed_100m_previous_day1"] * np.cos(rad)
W["shear"] = W["wind_speed_100m_previous_day1"] - W["wind_speed_10m_previous_day1"]
WB = W[[c for c in W.columns if c.endswith("previous_day1")] + ["u100", "v100", "shear"]].add_prefix("nwp_")

y = df["net_load_mw"].astype(float)
d = pd.DataFrame({"y": y, "hour": df["hour_local"], "dow": df["dow_local"], "doy": df["doy"]}, index=df.index)
s = d["y"].shift(H)
f = pd.DataFrame(index=d.index)
f["hour_sin"] = np.sin(2*np.pi*d["hour"]/24); f["hour_cos"] = np.cos(2*np.pi*d["hour"]/24)
f["dow_sin"] = np.sin(2*np.pi*d["dow"]/7); f["dow_cos"] = np.cos(2*np.pi*d["dow"]/7)
f["doy_sin"] = np.sin(2*np.pi*d["doy"]/365.25); f["doy_cos"] = np.cos(2*np.pi*d["doy"]/365.25)
for lag in [24, 25, 26, 48, 72, 168]:
    f[f"lag{lag}"] = d["y"].shift(lag)
f["roll24_mean"] = s.rolling(24).mean(); f["roll24_std"] = s.rolling(24).std()
f["roll24_max"] = s.rolling(24).max(); f["roll24_min"] = s.rolling(24).min()
f["roll168_mean"] = s.rolling(168).mean()
f = f.join(WB); f["target"] = d["y"]
f = f.dropna(); f = f[~f.index.isin(imputed)]

SP = {"train": ("2024-02-01", "2024-09-30 23:59:59"), "val": ("2024-10-01", "2025-09-30 23:59:59"),
      "test": ("2025-10-01", "2026-10-25 23:59:59")}
P = {k: f[(f.index >= pd.Timestamp(a, tz="UTC")) & (f.index <= pd.Timestamp(b, tz="UTC"))] for k, (a, b) in SP.items()}
# The day-ahead series begins on 1 January 2025, so the validation window used for the
# quantile selection is restricted to the months where all three price series exist.
P["val"] = P["val"][P["val"].index >= pd.Timestamp("2025-01-01", tz="UTC")]
feats = [c for c in f.columns if c != "target"]
xs = StandardScaler().fit(P["train"][feats].values)
Xtr, Xva, Xte = (xs.transform(P["train"][feats].values), xs.transform(P["val"][feats].values),
                 xs.transform(P["test"][feats].values))
ytr, yva, yte = P["train"].target.values, P["val"].target.values, P["test"].target.values
ys = StandardScaler().fit(ytr.reshape(-1, 1))
Ytr, Yva = ys.transform(ytr.reshape(-1, 1))[:, 0], ys.transform(yva.reshape(-1, 1))[:, 0]


def prices(path, idx):
    p = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime").sort_index()
    for c in ["marginalincrementalprice", "marginaldecrementalprice"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    hh = p[["marginalincrementalprice", "marginaldecrementalprice"]].resample("h").mean().reindex(idx)
    return hh.marginalincrementalprice.values, hh.marginaldecrementalprice.values


inc_v, dec_v = prices(IMB_VAL, P["val"].index)
DA_V = da_price.rate(P["val"].index)
inc_t, dec_t = prices(IMB, P["test"].index)
DA_T = da_price.rate(P["test"].index)


def cost(nf, act, inc, dec, da=None):
    da = C_DA if da is None else da
    dd = act - nf
    return np.nansum(np.asarray(da) * nf) / 1e6 + np.nansum(np.where(dd > 0, dd * inc, dd * dec)) / 1e6


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------- quantile MLP (pinball loss) ---------------------------------------
def train_qmlp(Xtr, ytr, Xva, yva, tau, seed=42, H1=32, H2=16, epochs=40, lr=3e-3, bs=256):
    rng = np.random.default_rng(seed)
    n, dim = Xtr.shape
    W1 = rng.normal(0, 1/np.sqrt(dim), (dim, H1)); b1 = np.zeros(H1)
    W2 = rng.normal(0, 1/np.sqrt(H1), (H1, H2)); b2 = np.zeros(H2)
    W3 = rng.normal(0, 1/np.sqrt(H2), (H2, 1)); b3 = np.zeros(1)
    ps = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    t = 0; best = (np.inf, None)

    def fwd(X):
        a1 = np.tanh(X @ W1 + b1); a2 = np.tanh(a1 @ W2 + b2)
        return a1, a2, (a2 @ W3 + b3)[:, 0]

    for ep in range(epochs):
        idx = rng.permutation(n)
        for k in range(0, n, bs):
            b = idx[k:k+bs]; x = Xtr[b]; yy = ytr[b]
            a1, a2, out = fwd(x)
            g = np.where(yy > out, -tau, 1 - tau)[:, None] / len(b)
            gW3 = a2.T @ g; gb3 = g.sum(0)
            g2 = (g @ W3.T) * (1 - a2 ** 2)
            gW2 = a1.T @ g2; gb2 = g2.sum(0)
            g1 = (g2 @ W2.T) * (1 - a1 ** 2)
            gW1 = x.T @ g1; gb1 = g1.sum(0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gg) in enumerate(zip(ps, grads)):
                m[i] = 0.9*m[i] + 0.1*gg; v[i] = 0.999*v[i] + 0.001*gg*gg
                p -= lr * (m[i]/(1-0.9**t)) / (np.sqrt(v[i]/(1-0.999**t)) + 1e-8)
        _, _, pv = fwd(Xva)
        e = np.mean(np.maximum(tau*(yva-pv), (tau-1)*(yva-pv)))
        if e < best[0]:
            best = (e, [p.copy() for p in ps])
    W1, b1, W2, b2, W3, b3 = best[1]
    return lambda X: (np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3)[:, 0]


def train_mean(Xtr, ytr, Xva, yva, seed=42):
    rng = np.random.default_rng(seed); n, dim = Xtr.shape
    H1 = H2 = None
    W1 = rng.normal(0, 1/np.sqrt(dim), (dim, 32)); b1 = np.zeros(32)
    W2 = rng.normal(0, 1/np.sqrt(32), (32, 16)); b2 = np.zeros(16)
    W3 = rng.normal(0, 1/np.sqrt(16), (16, 1)); b3 = np.zeros(1)
    ps = [W1, b1, W2, b2, W3, b3]; m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    t = 0; best = (np.inf, None)

    def fwd(X):
        a1 = np.tanh(X @ W1 + b1); a2 = np.tanh(a1 @ W2 + b2)
        return a1, a2, (a2 @ W3 + b3)[:, 0]
    for ep in range(40):
        idx = rng.permutation(n)
        for k in range(0, n, 256):
            b = idx[k:k+256]; x = Xtr[b]; yy = ytr[b]
            a1, a2, out = fwd(x)
            g = 2*(out-yy)[:, None]/len(b)
            gW3 = a2.T @ g; gb3 = g.sum(0)
            g2 = (g @ W3.T)*(1-a2**2); gW2 = a1.T @ g2; gb2 = g2.sum(0)
            g1 = (g2 @ W2.T)*(1-a1**2); gW1 = x.T @ g1; gb1 = g1.sum(0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]; t += 1
            for i, (p, gg) in enumerate(zip(ps, grads)):
                m[i] = 0.9*m[i]+0.1*gg; v[i] = 0.999*v[i]+0.001*gg*gg
                p -= 3e-3*(m[i]/(1-0.9**t))/(np.sqrt(v[i]/(1-0.999**t))+1e-8)
        _, _, pv = fwd(Xva)
        e = float(np.mean((pv-yva)**2))
        if e < best[0]:
            best = (e, [p.copy() for p in ps])
    W1, b1, W2, b2, W3, b3 = best[1]
    return lambda X: (np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3)[:, 0]


def to_mw(z):
    return z * ys.scale_[0] + ys.mean_[0]


# ---------- tau from theory ---------------------------------------------------
# cost(q) = P_DA*q + P_inc*E[(y-q)+] - P_dec*E[(q-y)+]
#   (short of the schedule, dd>0, pays P_inc; long, dd<0, RECEIVES P_dec for the surplus)
# dcost/dq = P_DA - P_inc*(1-F) - P_dec*F = 0  =>  tau* = (P_inc - P_DA)/(P_inc - P_dec)
tau_win = (inc_v.mean() - DA_V.mean()) / (inc_v.mean() - dec_v.mean())
mean_net = to_mw(train_mean(Xtr, Ytr, Xva, Yva)(Xva))
short = (yva - mean_net) > 0
p_short = np.nanmean(inc_v[short]); p_long = np.nanmean(dec_v[~short])
tau_side = (p_short - DA_V.mean()) / (p_short - p_long)
# the imbalance-only formula, which ignores the day-ahead term and assumes both sides are
# charged rather than one being paid: reported only for contrast with the earlier draft
tau_naive = inc_v.mean() / (inc_v.mean() + dec_v.mean())
print(f"validation window means: inc {inc_v.mean():.1f}  DA {DA_V.mean():.1f}  dec {dec_v.mean():.1f}"
      f"  -> tau* = {tau_win:.4f}")
print(f"validation by side: paid when short {p_short:.1f}, received when long {p_long:.1f}"
      f"  -> tau* = {tau_side:.4f}")
print(f"imbalance-only formula (not the settlement used here): {tau_naive:.4f}")
print(f"mean-forecast validation cost {cost(mean_net, yva, inc_v, dec_v, DA_V):.1f} M EUR, RMSE {rmse(yva, mean_net):.1f}")

# per-hour optimum: same formula, hour by hour, with the realised hour's own prices
tau_h_val = (inc_v - DA_V) / (inc_v - dec_v)
tau_h_test = (inc_t - DA_T) / (inc_t - dec_t)
for nm, th in (("validation", tau_h_val), ("test", tau_h_test)):
    ok = np.isfinite(th)
    print(f"per-hour tau* ({nm}): median {np.nanmedian(th):.4f} mean {np.nanmean(th):.4f} "
          f"share<=0 {100*np.nanmean(th[ok]<=0):.1f}% share>=1 {100*np.nanmean(th[ok]>=1):.1f}%")
pd.DataFrame({"window": ["validation"]*len(tau_h_val) + ["test"]*len(tau_h_test),
              "ts": list(P["val"].index) + list(P["test"].index),
              "tau_hour": np.concatenate([tau_h_val, tau_h_test]),
              "inc": np.concatenate([inc_v, inc_t]), "da": np.concatenate([DA_V, DA_T]),
              "dec": np.concatenate([dec_v, dec_t])}).to_csv(os.path.join(RESULTS, "tau_hourly.csv"), index=False)

# ---------- empirical tau sweep on validation ---------------------------------
sweep = []
for tau in np.arange(0.50, 0.951, 0.05):
    pv = to_mw(train_qmlp(Xtr, Ytr, Xva, Yva, tau)(Xva))
    sweep.append({"tau": round(float(tau), 2), "val_cost": cost(pv, yva, inc_v, dec_v, DA_V),
                  "val_RMSE": rmse(yva, pv), "val_bias": float(np.mean(pv - yva))})
sw = pd.DataFrame(sweep)
print("\n=== tau sweep on validation (cost M EUR) ===")
print(sw.round(1).to_string(index=False))
tau_star = float(sw.loc[sw.val_cost.idxmin(), "tau"])
print("empirical optimum tau* =", tau_star)

# ---------- controls on validation: mean + constant offset --------------------
offs = np.arange(-400, 401, 25)
oc = [{"offset": o, "val_cost": cost(mean_net + o, yva, inc_v, dec_v, DA_V)} for o in offs]
oc = pd.DataFrame(oc)
off_star = float(oc.loc[oc.val_cost.idxmin(), "offset"])
print("best constant offset on validation:", off_star, "MW, cost", round(oc.val_cost.min(), 1))

# ---------- test evaluation ---------------------------------------------------
rows = []
def add(name, nf, note=""):
    rows.append({"schedule": name, "test_RMSE": rmse(yte, nf),
                 "test_cost_MEUR": cost(nf, yte, inc_t, dec_t, DA_T),
                 "test_bias_MW": float(np.mean(nf - yte)), "note": note})

mean_test = to_mw(train_mean(Xtr, Ytr, Xva, Yva)(Xte))
add("Mean forecast (MLP, squared loss)", mean_test)
add("Mean + validation offset", mean_test + off_star)
for tau, lab in [(0.50, "q=0.50"), (tau_win, "theory"), (tau_star, "validation sweep"),
                 (tau_naive, "imbalance-only formula")]:
    add(f"Quantile MLP tau={tau:.4f} ({lab})", to_mw(train_qmlp(Xtr, Ytr, Xva, Yva, tau)(Xte)))
from sklearn.linear_model import QuantileRegressor as QR
for tau, lab in [(tau_star, "validation sweep"), (tau_naive, "imbalance-only formula")]:
    q = QR(quantile=tau, alpha=1e-4, solver="highs"); q.fit(Xtr, Ytr)
    add(f"Quantile ridge tau={tau:.4f} ({lab})", to_mw(q.predict(Xte)))

res = pd.DataFrame(rows)
print("\n=== test window, complete cost (realised day-ahead price) ===")
print(res.round(1).to_string(index=False))
perfect = cost(yte, yte, inc_t, dec_t, DA_T)
print(f"\nperfect foresight {perfect:.1f} M EUR; best previous model (MultiTask+NWP) read from dispatch_full.csv below")
best = res.test_cost_MEUR.min()
_mt = pd.read_csv(os.path.join(RESULTS, "dispatch_full.csv"))
_mt = float(_mt.loc[_mt.model == "MultiTask_nwp", "TOTAL_MEUR"].iloc[0])
print(f"best schedule here {best:.1f}; gap closed vs MultiTask ({_mt:.1f}): {_mt-best:.1f} M EUR; "
      f"fraction of MultiTask->perfect gap: {(_mt-best)/(_mt-perfect)*100:.1f}%")
res.to_csv(os.path.join(RESULTS, "quantile_cost.csv"), index=False)
sw.to_csv(os.path.join(RESULTS, "quantile_tau_sweep.csv"), index=False)
