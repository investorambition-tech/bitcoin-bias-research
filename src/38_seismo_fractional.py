#!/usr/bin/env python3
"""Cross-disciplinary battery I: seismology, fractional memory, EVT, p-adic, CF.

Pre-registered hypotheses
-------------------------
H1  Normalised inter-block times are exponential (Poisson) after removing the
    difficulty trend.  Test: KS vs Exp(1), CV, skew.
H2  Daily block counts are over-dispersed / clustered beyond a smooth rate.
    Test: Pearson chi2/df, Poisson GLM with 14 lagged counts vs offset-only.
H3  Daily log-hashrate has long memory (H != 0.5).  Test: R/S, DFA, GPH,
    shuffled surrogates.
H4  Normalised interval tails are heavy (GPD shape > 0).  Test: GPD fit.
H5  Winning nonces cluster in p-adic low digits beyond random.  Test: mean
    v_p(nonce_i - nonce_{i-1}) vs shuffled nonces.
H6  hash/target ratios follow Gauss-Kuzmin continued fractions.  Test:
    partial-quotient frequencies vs Gauss-Kuzmin.

All tests are descriptive/exploratory; p-values are reported without claiming
causal identification.  A negative result is a result.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import periodogram
from scipy.stats import chi2, genpareto, kstest

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
FRAME = OUT / "clean2_frame.parquet"

RNG = np.random.default_rng(20261130)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def hurst_rs(x: np.ndarray, min_n: int = 8, n_scales: int = 20):
    x = np.asarray(x, dtype=float)
    N = len(x)
    ns = np.unique(np.logspace(np.log10(min_n), np.log10(N // 2), n_scales).astype(int))
    rs = []
    for n in ns:
        vals = []
        for start in range(0, N - n + 1, n):
            seg = x[start:start + n]
            seg = seg - seg.mean()
            z = np.cumsum(seg)
            R = z.max() - z.min()
            S = seg.std(ddof=1)
            if S > 0:
                vals.append(R / S)
        if vals:
            rs.append(np.mean(vals))
    rs = np.asarray(rs)
    ok = rs > 0
    slope = np.polyfit(np.log(ns[ok]), np.log(rs[ok]), 1)[0]
    return float(slope), ns[ok], rs[ok]


def dfa(x: np.ndarray, min_n: int = 8, n_scales: int = 20):
    x = np.asarray(x, dtype=float)
    y = np.cumsum(x - x.mean())
    N = len(y)
    ns = np.unique(np.logspace(np.log10(min_n), np.log10(N // 4), n_scales).astype(int))
    F = []
    for n in ns:
        nseg = N // n
        rms = []
        for k in range(nseg):
            seg = y[k * n:(k + 1) * n]
            t = np.arange(n)
            coef = np.polyfit(t, seg, 1)
            trend = np.polyval(coef, t)
            rms.append(np.mean((seg - trend) ** 2))
        if rms:
            F.append(np.sqrt(np.mean(rms)))
    F = np.asarray(F)
    ok = F > 0
    slope = np.polyfit(np.log(ns[ok]), np.log(F[ok]), 1)[0]
    return float(slope), ns[ok], F[ok]


def mfdfa(x: np.ndarray, qs=(-5, -3, -1, 1, 3, 5), min_n: int = 8, n_scales: int = 16):
    x = np.asarray(x, dtype=float)
    y = np.cumsum(x - x.mean())
    N = len(y)
    ns = np.unique(np.logspace(np.log10(min_n), np.log10(N // 4), n_scales).astype(int))
    out = []
    for q in qs:
        Fq = []
        for n in ns:
            nseg = N // n
            vals = []
            for k in range(nseg):
                seg = y[k * n:(k + 1) * n]
                t = np.arange(n)
                coef = np.polyfit(t, seg, 1)
                e = seg - np.polyval(coef, t)
                vals.append(np.mean(e ** 2))
            vals = np.asarray(vals)
            if q == 0:
                Fq.append(np.exp(0.5 * np.mean(np.log(vals))))
            else:
                Fq.append(np.mean(vals ** (q / 2)) ** (1 / q))
        Fq = np.asarray(Fq)
        ok = Fq > 0
        h = np.polyfit(np.log(ns[ok]), np.log(Fq[ok]), 1)[0]
        out.append({"q": q, "h": float(h)})
    return out


def gph(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    f, I = periodogram(x)
    N = len(x)
    m = int(np.sqrt(N))
    j = np.arange(1, m + 1)
    lam = 2 * np.pi * j / N
    X = np.log(4 * np.sin(lam / 2) ** 2)
    Y = np.log(I[j])
    slope = np.polyfit(X, Y, 1)[0]
    return float(-slope)


def vp(n: int, p: int) -> int:
    if n == 0:
        return 32
    k = 0
    while n % p == 0:
        n //= p
        k += 1
    return k


def cf_quotients(x: float, max_terms: int = 16):
    a = []
    for _ in range(max_terms):
        if x < 1e-12:
            break
        inv = 1.0 / x
        ai = int(inv)
        a.append(ai)
        x = inv - ai
    return a


# --------------------------------------------------------------------------- #
# load + daily aggregates
# --------------------------------------------------------------------------- #
df = pd.read_parquet(
    FRAME,
    columns=["height", "timestamp", "difficulty", "pool_clean", "nonce", "hash", "bits"],
).sort_values("height").reset_index(drop=True)
df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.floor("D")
df["dt"] = df["timestamp"].diff()

daily = df.groupby("date").agg(
    blocks=("height", "size"),
    diff=("difficulty", "median"),
    ts_min=("timestamp", "min"),
    ts_max=("timestamp", "max"),
).asfreq("D")
daily["blocks"] = daily["blocks"].fillna(0).astype(float)
daily["hashrate"] = daily["blocks"] * daily["diff"] * (2 ** 32) / 86400.0
daily["log_hashrate"] = np.log(daily["hashrate"].clip(lower=1.0))
daily.to_csv(OUT / "CROSS_DAILY.csv")

res = {"n_blocks": int(len(df)), "n_days": int(len(daily))}

# --------------------------------------------------------------------------- #
# H1: normalised inter-block times
# --------------------------------------------------------------------------- #
mask = (df["dt"] > 0) & (df["dt"] < 6 * 3600)
dt = df.loc[mask, "dt"].to_numpy(dtype=float)
diff = df.loc[mask, "difficulty"].to_numpy(dtype=float)
x = dt / diff
# local normalisation: rolling median over 2016 blocks (difficulty epoch)
xser = pd.Series(x)
local = xser.rolling(2016, center=True, min_periods=201).median()
y = (xser / local).dropna().to_numpy()
y = y / y.mean()
ks = kstest(y, "expon")
res["H1_intervals"] = {
    "n_used": int(len(y)),
    "excluded_nonpositive_or_long": int((~mask).sum()),
    "mean": float(y.mean()),
    "cv": float(y.std(ddof=1) / y.mean()),
    "skew": float(stats.skew(y)),
    "kurtosis": float(stats.kurtosis(y)),
    "ks_exp_p": float(ks.pvalue),
    "ks_exp_D": float(ks.statistic),
    "p99": float(np.quantile(y, 0.99)),
    "p999": float(np.quantile(y, 0.999)),
}

# --------------------------------------------------------------------------- #
# H2: daily counts — overdispersion + Hawkes GLM
# --------------------------------------------------------------------------- #
import statsmodels.api as sm

counts = daily["blocks"].to_numpy(dtype=float)
rate = pd.Series(counts).rolling(28, center=True, min_periods=7).mean().to_numpy()
rate = np.where(np.isfinite(rate) & (rate > 0.1), rate, np.nan)
ok = np.isfinite(rate)
pearson = np.sum((counts[ok] - rate[ok]) ** 2 / rate[ok]) / max(1, ok.sum() - 1)
res["H2_counts"] = {
    "mean_blocks_day": float(np.nanmean(counts)),
    "var_blocks_day": float(np.nanvar(counts, ddof=1)),
    "pearson_chi2_over_df": float(pearson),
    "fano_factor": float(np.nanvar(counts, ddof=1) / np.nanmean(counts)),
}

# Poisson GLM with 14 lagged counts, offset = log(past 28-day mean)
lag = 14
X = pd.concat([pd.Series(counts).shift(k) for k in range(1, lag + 1)], axis=1)
X.columns = [f"lag{k}" for k in range(1, lag + 1)]
off = pd.Series(counts).rolling(28, min_periods=7).mean().shift(1)
data = pd.concat([pd.Series(counts, name="y"), X, off.rename("off")], axis=1).dropna()
data = data[data["off"] > 0.1]
Xm = sm.add_constant(data[[f"lag{k}" for k in range(1, lag + 1)]])
glm = sm.GLM(data["y"], Xm, family=sm.families.Poisson(), offset=np.log(data["off"])).fit()
glm0 = sm.GLM(data["y"], np.ones((len(data), 1)), family=sm.families.Poisson(),
              offset=np.log(data["off"])).fit()
res["H2_hawkes_glm"] = {
    "n_days": int(len(data)),
    "aic_offset_only": float(glm0.aic),
    "aic_lags": float(glm.aic),
    "delta_aic": float(glm0.aic - glm.aic),
    "branching_sum_lags": float(glm.params[1:].sum()),
    "lag1_coef": float(glm.params["lag1"]),
    "lag1_p": float(glm.pvalues["lag1"]),
    "lag7_coef": float(glm.params["lag7"]),
    "lag7_p": float(glm.pvalues["lag7"]),
}

# time-rescaling KS: uniform u given smooth daily rate
lam = pd.Series(counts).rolling(28, center=True, min_periods=7).mean().fillna(np.mean(counts)).to_numpy()
cum = np.concatenate([[0.0], np.cumsum(lam)])
day_idx = ((df["timestamp"] // 86400) - (df["timestamp"].min() // 86400)).to_numpy(dtype=int)
day_idx = np.clip(day_idx, 0, len(lam) - 1)
u = (cum[day_idx] + RNG.random(len(day_idx)) * lam[day_idx]) / cum[-1]
u = u[(u > 0) & (u < 1)]
ks_u = kstest(u, "uniform")
res["H2_time_rescaling"] = {"ks_p": float(ks_u.pvalue), "ks_D": float(ks_u.statistic)}

# --------------------------------------------------------------------------- #
# H3: long memory
# --------------------------------------------------------------------------- #
lh = daily["log_hashrate"].dropna().to_numpy()
# detrend with a 365-day centred median to remove the hardware trend
trend = pd.Series(lh).rolling(365, center=True, min_periods=90).median()
resid = (pd.Series(lh) - trend).dropna().to_numpy()
h_rs, _, _ = hurst_rs(resid)
h_dfa, _, _ = dfa(resid)
d_gph = gph(resid)

# shuffled surrogate CI for DFA
null_h = []
for _ in range(200):
    null_h.append(dfa(RNG.permutation(resid))[0])
null_h = np.asarray(null_h)
# log returns (remove trend entirely)
ret = np.diff(lh)
h_rs_ret, _, _ = hurst_rs(ret)
h_dfa_ret, _, _ = dfa(ret)
res["H3_long_memory"] = {
    "n": int(len(resid)),
    "H_rs": h_rs,
    "H_dfa": h_dfa,
    "H_dfa_null_mean": float(null_h.mean()),
    "H_dfa_null_sd": float(null_h.std(ddof=1)),
    "H_dfa_z": float((h_dfa - null_h.mean()) / null_h.std(ddof=1)),
    "GPH_d": d_gph,
    "H_rs_returns": h_rs_ret,
    "H_dfa_returns": h_dfa_ret,
}

mf = mfdfa(resid)
pd.DataFrame(mf).to_csv(OUT / "CROSS_MFDFA.csv", index=False)
hs = np.array([m["h"] for m in mf])
res["H3_mfdfa"] = {"h_min": float(hs.min()), "h_max": float(hs.max()),
                   "delta_h": float(hs.max() - hs.min())}

# --------------------------------------------------------------------------- #
# H4: EVT on normalised intervals
# --------------------------------------------------------------------------- #
u99 = np.quantile(y, 0.99)
exc = y[y > u99] - u99
xi, loc, sigma = genpareto.fit(exc, floc=0)
res["H4_evt"] = {
    "threshold": float(u99),
    "n_exceed": int(len(exc)),
    "shape_xi": float(xi),
    "scale_sigma": float(sigma),
    "tail_index": float(1 / xi) if xi > 0 else None,
    "infinite_variance": bool(xi > 0.5),
}

# --------------------------------------------------------------------------- #
# H5: p-adic clustering of nonces within pools
# --------------------------------------------------------------------------- #
padic = []
for pool in df["pool_clean"].value_counts().head(20).index:
    sub = df[df["pool_clean"] == pool].sort_values("height")
    n = sub["nonce"].to_numpy(dtype=np.uint64)
    if len(n) < 2000:
        continue
    n = n[:20000]
    d = (n[1:].astype(np.int64) - n[:-1].astype(np.int64)) & 0xFFFFFFFF
    for p in (2, 3, 5, 7):
        obs = np.mean([vp(int(v), p) for v in d])
        perm = RNG.permutation(n)
        dp = (perm[1:].astype(np.int64) - perm[:-1].astype(np.int64)) & 0xFFFFFFFF
        null = np.mean([vp(int(v), p) for v in dp])
        padic.append({"pool": pool, "p": p, "n": len(d),
                      "mean_vp": float(obs), "null_mean_vp": float(null),
                      "expected_random": 1.0 / (p - 1)})
padic_df = pd.DataFrame(padic)
padic_df.to_csv(OUT / "CROSS_PADIC.csv", index=False)
res["H5_padic"] = {
    "max_excess": float((padic_df["mean_vp"] - padic_df["null_mean_vp"]).max()),
    "n_tests": int(len(padic_df)),
}

# --------------------------------------------------------------------------- #
# H6: continued fractions of hash/target
# --------------------------------------------------------------------------- #
def target_from_bits(b):
    e = (b >> 24) & 0xFF
    m = b & 0x007FFFFF
    return m * (256 ** (e - 3))


sample = df.sample(min(50000, len(df)), random_state=42)
ratio = []
for h, b in zip(sample["hash"], sample["bits"]):
    t = target_from_bits(int(b))
    ratio.append(int(h, 16) / t)
ratio = np.asarray(ratio)
ratio = ratio[(ratio > 0) & (ratio < 1)]
quot = []
for r in ratio:
    qs = cf_quotients(float(r))
    quot.extend(qs[1:])  # skip the first quotient; Gauss-Kuzmin applies to the tail
quot = np.asarray(quot)
# Gauss-Kuzmin P(a=k) = log2(1 + 1/(k(k+2)))
kmax = 10
obs = np.array([(quot == k).sum() for k in range(1, kmax + 1)], dtype=float)
exp = np.array([math.log2(1 + 1 / (k * (k + 2))) for k in range(1, kmax + 1)]) * len(quot)
chi = float(((obs - exp) ** 2 / exp).sum())
res["H6_continued_fraction"] = {
    "n_ratios": int(len(ratio)),
    "n_quotients": int(len(quot)),
    "p_a1": float((quot == 1).mean()),
    "gauss_kuzmin_p_a1": float(math.log2(4 / 3)),
    "chi2_k1_10": chi,
    "chi2_df": kmax - 1,
    "chi2_p": float(chi2.sf(chi, kmax - 1)),
}

# --------------------------------------------------------------------------- #
# save
# --------------------------------------------------------------------------- #
(OUT / "CROSS_SEISMO_FRACTIONAL.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
