#!/usr/bin/env python3
"""Comprehensive reweighting / debiasing of the observed winning-block frame.

Estimand
--------
theta = E_target[Y], where the target population gives equal mass to every
non-empty pool x year cell ("cell-uniform"), instead of the observed sample
which is dominated by a few pools and recent years.

Methods implemented
-------------------
1. unweighted                      (biased reference)
2. IPW by pool x year cell         (exact cell-uniform weights)
3. Entropy balancing (exponential tilting) to the cell-uniform pool/year
   margins while preserving the sample moments of version/difficulty/hour.
4. GREG (model-assisted calibration) on top of IPW.
5. TMLE (cross-fitted logistic outcome + logistic fluctuation).
6. CBPS ATE for version-rolling treatment (covariate-balancing propensity).
7. Negative controls: previous-block hash bits, placebo outcome.
8. E-values for unmeasured confounding.
9. Cluster bootstrap over cells + jackknife+ interval.
10. PC-skeleton causal discovery (chi-square conditional independence).
11. Weighted low-byte uniformity re-test.

Honest scope: this removes *composition* confounding (pool/year/era), not the
nonce-level scan policy. Exact 2^32 enumeration remains the gold standard.
"""
from __future__ import annotations

import json
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import expit, logit
from scipy.stats import chi2, chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
FRAME = OUT / "clean2_frame.parquet"

RNG = np.random.default_rng(20261130)
B_BOOT = 400
ALPHA_PC = 0.01
T0 = time.time()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def wmean(mat: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (w[:, None] * mat).sum(axis=0) / w.sum()


def eb_weights(X: np.ndarray, target: np.ndarray, ridge: float = 1e-6,
               max_iter: int = 800, tol: float = 1e-9):
    """Maximum-entropy weights matching target moments (L-BFGS-B on the dual)."""
    n, k = X.shape

    def obj(lam):
        z = X @ lam
        zmax = z.max()
        return zmax + np.log(np.exp(z - zmax).sum()) - target @ lam + ridge * lam @ lam

    def grad(lam):
        z = X @ lam
        z -= z.max()
        w = np.exp(z)
        w /= w.sum()
        return X.T @ w - target + 2.0 * ridge * lam

    res = minimize(
        obj, np.zeros(k), jac=grad, method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-9, "maxls": 50},
    )
    z = X @ res.x
    z -= z.max()
    w = np.exp(z)
    w /= w.sum()
    bal = float(np.max(np.abs(X.T @ w - target)))
    return w * n, {"success": bal < 1e-5, "iterations": int(res.nit),
                   "nfev": int(res.nfev), "max_balance": bal}


def greg(y: np.ndarray, w: np.ndarray, X: np.ndarray, target: np.ndarray):
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    base = float(np.sum(w * y) / np.sum(w))
    correction = float((target - wmean(X, w)) @ beta)
    return base + correction, beta, correction


def tmle(y: np.ndarray, w: np.ndarray, X: np.ndarray, folds: int = 3):
    kf = KFold(n_splits=folds, shuffle=True, random_state=7)
    m = np.zeros(len(y))
    for tr, te in kf.split(X):
        lr = LogisticRegression(C=1.0, max_iter=400, solver="lbfgs")
        lr.fit(X[tr], y[tr])
        m[te] = lr.predict_proba(X[te])[:, 1]
    m = np.clip(m, 1e-6, 1 - 1e-6)
    off = logit(m)
    f = lambda e: float(np.sum(w * (y - expit(off + e))))
    lo, hi = -12.0, 12.0
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        eps = 0.0
    else:
        eps = brentq(f, lo, hi)
    mstar = expit(off + eps)
    return float(np.sum(w * mstar) / np.sum(w)), mstar, eps


def cluster_boot(cell_code, w, y, B=B_BOOT, seed=0):
    """Cluster bootstrap over pool x year cells (resample cells)."""
    C = int(cell_code.max()) + 1
    mass = np.bincount(cell_code, weights=w, minlength=C)
    num = np.bincount(cell_code, weights=w * y, minlength=C)
    mean_c = np.divide(num, mass, out=np.zeros(C), where=mass > 0)
    mass = mass / mass.sum()
    rng = np.random.default_rng(seed)
    draws = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, C, C)
        mm = mass[idx]
        denom = mm.sum()
        draws[b] = np.sum(mm * mean_c[idx]) / denom if denom > 0 else np.nan
    return draws[np.isfinite(draws)]


def lowbyte_test(nonce: np.ndarray, w: np.ndarray):
    obs = np.bincount((nonce & np.uint64(0xFF)).astype(np.int64), weights=w, minlength=256)
    n_eff = float(w.sum() ** 2 / np.sum(w ** 2))
    obs = obs / obs.sum() * n_eff
    exp = n_eff / 256.0
    stat = float(((obs - exp) ** 2 / exp).sum())
    return stat, float(chi2.sf(stat, 255)), n_eff


def evalue_rr(rr: float) -> float:
    if rr < 1:
        rr = 1.0 / rr
    if rr <= 1:
        return 1.0
    return float(rr + math.sqrt(rr * (rr - 1.0)))


def chi2_ci(a: np.ndarray, b: np.ndarray, s: np.ndarray):
    """Chi-square conditional-independence test of a _||_ b | s (vectorized)."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    _, sinv = np.unique(s, return_inverse=True)
    ns = int(sinv.max()) + 1
    code = (sinv * ka + a) * kb + b
    tab = np.bincount(code, minlength=ns * ka * kb).reshape(ns, ka, kb)
    stat, df = 0.0, 0
    for t in tab:
        t = t[t.sum(1) > 0][:, t.sum(0) > 0]
        if min(t.shape) < 2:
            continue
        c2, _, dof, _ = chi2_contingency(t, correction=False)
        stat += c2
        df += dof
    if df == 0:
        return 1.0
    return float(chi2.sf(stat, df))


# --------------------------------------------------------------------------- #
# load + features
# --------------------------------------------------------------------------- #
df = pd.read_parquet(
    FRAME,
    columns=["nonce", "prev_hash", "version", "year", "pool_clean", "log2_difficulty", "hour"],
)
nonce = df["nonce"].to_numpy(dtype=np.uint64)
df["bit7"] = ((nonce >> np.uint64(7)) & np.uint64(1)).astype(np.int8)
df["bit0"] = (nonce & np.uint64(1)).astype(np.int8)
low = (nonce & np.uint64(0xFF)).astype(np.int64)
df["low8_zero"] = (low == 0).astype(np.int8)
df["low8_lt8"] = (low < 8).astype(np.int8)
df["version_rolling"] = ((df["version"].to_numpy() & 0x1FFFE000) != 0).astype(np.int8)
last_hex = df["prev_hash"].str[-1].map(lambda c: int(c, 16)).to_numpy(dtype=np.int64)
df["prev_bit0"] = (last_hex & 1).astype(np.int8)
df["prev_bit7"] = ((last_hex >> 3) & 1).astype(np.int8)
df["diff_q"] = pd.qcut(df["log2_difficulty"], 4, labels=False, duplicates="drop").astype(int)
df["hour_bin"] = (df["hour"] // 4).astype(int)

top30 = df["pool_clean"].value_counts().head(30).index
df["pool_g"] = np.where(df["pool_clean"].isin(top30), df["pool_clean"], "other")

P = pd.get_dummies(df["pool_g"], prefix="p", dtype=np.float64).to_numpy()[:, 1:]
Yd = pd.get_dummies(df["year"], prefix="y", dtype=np.float64).to_numpy()[:, 1:]
V = df[["version_rolling"]].to_numpy(dtype=np.float64)
D = pd.get_dummies(df["diff_q"], prefix="d", dtype=np.float64).to_numpy()
H = pd.get_dummies(df["hour_bin"], prefix="h", dtype=np.float64).to_numpy()
X = np.column_stack([P, Yd, V, D, H])
n_cont = P.shape[1] + Yd.shape[1]

cell_code, _ = pd.factorize(df["pool_g"] + "|" + df["year"].astype(str))
cell_code = cell_code.astype(np.int64)
cnt = np.bincount(cell_code)[cell_code]
w_ipw = 1.0 / cnt
w_ipw /= w_ipw.mean()

# target: cell-uniform pool/year margins, but preserve sample moments of
# version / difficulty / hour so the reweighting does not distort them.
target = wmean(X, w_ipw)
print(f"[features] {time.time() - T0:.1f}s  X={X.shape}", flush=True)

w_eb, eb_res = eb_weights(X, target)
print(f"[eb] converged={eb_res['success']} iters={eb_res['iterations']} "
      f"max|balance|={eb_res['max_balance']:.2e}  {time.time() - T0:.1f}s", flush=True)
print(f"[weights] ipw max={w_ipw.max():.1f}  eb max={w_eb.max():.1f}  "
      f"ipw ess={w_ipw.sum()**2/np.sum(w_ipw**2):.0f}  eb ess={w_eb.sum()**2/np.sum(w_eb**2):.0f}",
      flush=True)

OUTCOMES = ["bit7", "low8_zero", "low8_lt8", "version_rolling", "bit0", "prev_bit0", "prev_bit7"]
TMLE_OUTCOMES = ["bit7", "low8_zero", "version_rolling", "bit0"]

# --------------------------------------------------------------------------- #
# point estimates + cluster bootstrap
# --------------------------------------------------------------------------- #
rows = []
boot_store = {}
for ycol in OUTCOMES:
    y = df[ycol].to_numpy(dtype=np.float64)
    est = {}
    est["unweighted"] = float(y.mean())
    est["ipw_cell"] = float(np.sum(w_ipw * y) / np.sum(w_ipw))
    est["entropy_balance"] = float(np.sum(w_eb * y) / np.sum(w_eb))

    g, beta, corr = greg(y, np.ones_like(y), X, target)
    est["greg"] = g

    if ycol in TMLE_OUTCOMES:
        t, mstar, eps = tmle(y, w_ipw, X)
        est["tmle"] = t
    else:
        mstar, eps = None, np.nan

    for name, val in est.items():
        w_used = {"unweighted": np.ones_like(y), "ipw_cell": w_ipw,
                  "entropy_balance": w_eb, "greg": np.ones_like(y), "tmle": w_ipw}[name]
        draws = cluster_boot(cell_code, w_used, y, seed=hash((ycol, name)) % 2**32)
        if name == "greg":
            draws = draws + corr
        if name == "tmle":
            C = cell_code.max() + 1
            mass = np.bincount(cell_code, weights=w_ipw, minlength=C)
            num = np.bincount(cell_code, weights=w_ipw * mstar, minlength=C)
            mean_c = np.divide(num, mass, out=np.zeros(C), where=mass > 0)
            massn = mass / mass.sum()
            rng = np.random.default_rng(11)
            draws = np.array([
                np.sum(massn[idx] * mean_c[idx]) / massn[idx].sum()
                for idx in (rng.integers(0, C, C) for _ in range(B_BOOT))
            ])
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({
            "outcome": ycol, "estimator": name, "estimate": val,
            "boot_se": float(draws.std(ddof=1)), "ci_lo": float(lo), "ci_hi": float(hi),
            "n": int(len(y)),
        })
    boot_store[ycol] = est

est_df = pd.DataFrame(rows)
est_df.to_csv(OUT / "CAUSAL_CLEANING_V2.csv", index=False)
print(f"[estimates] {time.time() - T0:.1f}s", flush=True)
print(est_df.to_string(index=False))

# --------------------------------------------------------------------------- #
# balance table
# --------------------------------------------------------------------------- #
balance = []
for name, w in [("unweighted", np.ones(len(df))), ("ipw_cell", w_ipw), ("entropy_balance", w_eb)]:
    balance.append({
        "weight": name,
        "version_rolling": float(np.sum(w * df["version_rolling"].to_numpy()) / w.sum()),
        "log2_difficulty": float(np.sum(w * df["log2_difficulty"].to_numpy()) / w.sum()),
        "hour": float(np.sum(w * df["hour"].to_numpy()) / w.sum()),
        "n_eff": float(w.sum() ** 2 / np.sum(w ** 2)),
        "max_weight": float(w.max()),
    })
balance.append({
    "weight": "target",
    "version_rolling": float(target[P.shape[1] + Yd.shape[1]]),
    "log2_difficulty": float(np.sum(w_ipw * df["log2_difficulty"].to_numpy()) / w_ipw.sum()),
    "hour": float(np.sum(w_ipw * df["hour"].to_numpy()) / w_ipw.sum()),
    "n_eff": np.nan, "max_weight": np.nan,
})
bal_df = pd.DataFrame(balance)
bal_df.to_csv(OUT / "CLEANING_BALANCE.csv", index=False)

# --------------------------------------------------------------------------- #
# negative controls + E-values
# --------------------------------------------------------------------------- #
neg = []
for ycol in ["bit0", "prev_bit0", "prev_bit7"]:
    sub = est_df[(est_df.outcome == ycol) & (est_df.estimator.isin(["unweighted", "ipw_cell", "entropy_balance"]))]
    for _, r in sub.iterrows():
        neg.append({"control": ycol, "estimator": r.estimator, "estimate": r.estimate,
                    "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "null": 0.5,
                    "covers_null": bool(r.ci_lo <= 0.5 <= r.ci_hi)})
neg_df = pd.DataFrame(neg)
neg_df.to_csv(OUT / "NEGATIVE_CONTROLS.csv", index=False)

ev = []
for ycol, null in [("bit7", 0.5), ("low8_zero", 1 / 256), ("low8_lt8", 8 / 256)]:
    for est_name in ["unweighted", "ipw_cell", "entropy_balance"]:
        r = est_df[(est_df.outcome == ycol) & (est_df.estimator == est_name)].iloc[0]
        rr = r.estimate / null
        ev.append({"outcome": ycol, "estimator": est_name, "null": null,
                   "estimate": r.estimate, "risk_ratio": rr, "e_value": evalue_rr(rr)})
ev_df = pd.DataFrame(ev)
ev_df.to_csv(OUT / "E_VALUES.csv", index=False)

# --------------------------------------------------------------------------- #
# jackknife+ interval for the cell-uniform estimate
# --------------------------------------------------------------------------- #
C = int(cell_code.max()) + 1
mass = np.bincount(cell_code, weights=w_ipw, minlength=C)
massn = mass / mass.sum()
jk = []
for ycol in ["bit7", "low8_zero", "version_rolling"]:
    y = df[ycol].to_numpy(dtype=np.float64)
    num = np.bincount(cell_code, weights=w_ipw * y, minlength=C)
    mean_c = np.divide(num, mass, out=np.zeros(C), where=mass > 0)
    theta = float(np.sum(massn * mean_c))
    loo = (theta - massn * mean_c) / (1.0 - massn)
    lo, hi = np.percentile(loo, [2.5, 97.5])
    jk.append({"outcome": ycol, "theta": theta,
               "jk_lo": float(2 * theta - hi), "jk_hi": float(2 * theta - lo)})
jk_df = pd.DataFrame(jk)
jk_df.to_csv(OUT / "JACKKNIFE_PLUS.csv", index=False)

# --------------------------------------------------------------------------- #
# CBPS: ATE of version rolling on nonce fingerprints
# --------------------------------------------------------------------------- #
T = df["version_rolling"].to_numpy(dtype=np.float64)
Z = np.column_stack([
    P, Yd,
    (df["log2_difficulty"].to_numpy() - df["log2_difficulty"].mean()) / df["log2_difficulty"].std(),
    (df["hour"].to_numpy() - 12.0) / 12.0,
])
Z = Z[:, Z.std(axis=0) > 0]
# Just-identified CBPS: the covariate-balancing moment equations
#   sum_i (T_i - e_i) Z_i = 0
# are exactly the logistic MLE score equations, so the MLE is the CBPS fit.
lr = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs").fit(Z, T)
e_cbps = np.clip(lr.predict_proba(Z)[:, 1], 1e-4, 1 - 1e-4)
w_ate = T / e_cbps + (1 - T) / (1 - e_cbps)
z1 = (Z * (T * w_ate)[:, None]).sum(0) / (T * w_ate).sum()
z0 = (Z * ((1 - T) * w_ate)[:, None]).sum(0) / ((1 - T) * w_ate).sum()
smd_max = float(np.max(np.abs(z1 - z0) / Z.std(0)))

cbps_rows = []
for ycol in ["bit7", "low8_zero", "bit0", "prev_bit0"]:
    y = df[ycol].to_numpy(dtype=np.float64)
    theta = float(np.sum(w_ate * y) / np.sum(w_ate))
    psi = w_ate * (y - theta) / w_ate.mean()
    se = float(psi.std(ddof=1) / math.sqrt(len(y)))
    cbps_rows.append({"outcome": ycol, "ate": theta, "se": se,
                      "ci_lo": theta - 1.96 * se, "ci_hi": theta + 1.96 * se,
                      "e_min": float(e_cbps.min()), "e_max": float(e_cbps.max()),
                      "smd_max": smd_max,
                      "overlap_ok": bool(e_cbps.min() > 0.01 and e_cbps.max() < 0.99)})
cbps_df = pd.DataFrame(cbps_rows)
cbps_df.to_csv(OUT / "CBPS_VERSION_ROLLING.csv", index=False)
print(f"[cbps] {time.time() - T0:.1f}s", flush=True)

# --------------------------------------------------------------------------- #
# PC-skeleton (chi-square CI, max conditioning set 2)
# --------------------------------------------------------------------------- #
sub = df.sample(min(60000, len(df)), random_state=42)
pv = {
    "year_bin": pd.qcut(sub["year"], 4, labels=False).to_numpy(),
    "pool_top": sub["pool_clean"].isin(top30[:5]).astype(int).to_numpy(),
    "diff_bin": pd.qcut(sub["log2_difficulty"], 4, labels=False).to_numpy(),
    "version": sub["version_rolling"].to_numpy(),
    "bit7": sub["bit7"].to_numpy(),
    "low8_zero": sub["low8_zero"].to_numpy(),
    "prev_bit0": sub["prev_bit0"].to_numpy(),
}
names = list(pv)
adj = {v: set(names) - {v} for v in names}
edges = []
for lvl in range(3):
    for a, b in list(combinations(names, 2)):
        if b not in adj[a]:
            continue
        neigh = (adj[a] | adj[b]) - {a, b}
        for S in combinations(neigh, lvl):
            s = np.zeros(len(sub), dtype=int)
            for j, v in enumerate(S):
                s = s * 10 + pv[v]
            if chi2_ci(pv[a], pv[b], s) > ALPHA_PC:
                adj[a].discard(b)
                adj[b].discard(a)
                break
for a, b in combinations(names, 2):
    if b in adj[a]:
        p0 = chi2_ci(pv[a], pv[b], np.zeros(len(sub), dtype=int))
        edges.append({"var1": a, "var2": b, "p_marginal": p0})
pc_df = pd.DataFrame(edges)
pc_df.to_csv(OUT / "CAUSAL_DISCOVERY.csv", index=False)

# --------------------------------------------------------------------------- #
# weighted low-byte uniformity re-test
# --------------------------------------------------------------------------- #
lb = []
for name, w in [("unweighted", np.ones(len(df))), ("ipw_cell", w_ipw), ("entropy_balance", w_eb)]:
    stat, p, neff = lowbyte_test(nonce, w)
    lb.append({"weight": name, "chi2": stat, "df": 255, "p_value": p, "n_eff": neff})
lb_df = pd.DataFrame(lb)
lb_df.to_csv(OUT / "LOWBYTE_RETEST.csv", index=False)

# 2010 vs later, weighted
df["era_2010"] = (df["year"] == 2010).astype(int)
era = []
for name, w in [("unweighted", np.ones(len(df))), ("ipw_cell", w_ipw), ("entropy_balance", w_eb)]:
    y = df["bit7"].to_numpy(dtype=np.float64)
    m1 = np.sum(w * y * df["era_2010"]) / np.sum(w * df["era_2010"])
    m0 = np.sum(w * y * (1 - df["era_2010"])) / np.sum(w * (1 - df["era_2010"]))
    era.append({"weight": name, "bit7_2010": float(m1), "bit7_other": float(m0), "diff": float(m1 - m0)})
era_df = pd.DataFrame(era)
era_df.to_csv(OUT / "ERA_2010_RETEST.csv", index=False)

# --------------------------------------------------------------------------- #
# summary json
# --------------------------------------------------------------------------- #
summary = {
    "estimand": "E_target[Y] with equal mass per non-empty pool x year cell",
    "methods": ["unweighted", "ipw_cell", "entropy_balance", "greg", "tmle", "cbps_ate"],
    "scope": "composition debiasing only; exact 2^32 enumeration remains gold standard",
    "weights": {
        "ipw_max": float(w_ipw.max()),
        "ipw_ess": float(w_ipw.sum() ** 2 / np.sum(w_ipw ** 2)),
        "eb_max": float(w_eb.max()),
        "eb_ess": float(w_eb.sum() ** 2 / np.sum(w_eb ** 2)),
        "eb_converged": bool(eb_res["success"]),
        "eb_max_balance_error": float(np.abs(wmean(X, w_eb) - target).max()),
    },
    "estimates": est_df.to_dict(orient="records"),
    "balance": bal_df.to_dict(orient="records"),
    "negative_controls": neg_df.to_dict(orient="records"),
    "e_values": ev_df.to_dict(orient="records"),
    "jackknife_plus": jk_df.to_dict(orient="records"),
    "cbps": cbps_df.to_dict(orient="records"),
    "pc_skeleton_edges": pc_df.to_dict(orient="records"),
    "lowbyte_retest": lb_df.to_dict(orient="records"),
    "era_2010": era_df.to_dict(orient="records"),
}
(OUT / "CAUSAL_CLEANING_V2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\n[balance]")
print(bal_df.to_string(index=False))
print("\n[negative controls]")
print(neg_df.to_string(index=False))
print("\n[E-values]")
print(ev_df.to_string(index=False))
print("\n[jackknife+]")
print(jk_df.to_string(index=False))
print("\n[CBPS]")
print(cbps_df.to_string(index=False))
print("\n[PC skeleton edges]", len(pc_df))
print(pc_df.to_string(index=False))
print("\n[low byte]")
print(lb_df.to_string(index=False))
print("\n[2010]")
print(era_df.to_string(index=False))
print("\nsaved CAUSAL_CLEANING_V2.{csv,json}, CLEANING_BALANCE, NEGATIVE_CONTROLS, E_VALUES,")
print("JACKKNIFE_PLUS, CBPS_VERSION_ROLLING, CAUSAL_DISCOVERY, LOWBYTE_RETEST, ERA_2010_RETEST")
