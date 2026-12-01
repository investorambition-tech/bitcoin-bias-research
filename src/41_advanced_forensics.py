#!/usr/bin/env python3
"""Advanced forensics: ruptures (PELT/Binseg/BottomUp) + pywt wavelets + clustering.

This extends 40_forensics.py with:
  - ruptures change-point detection (3 methods, consensus)
  - pywt wavelet anomaly detection
  - time-series clustering of pools by fingerprint
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import ruptures as rpt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
FRAME = OUT / "clean2_frame.parquet"

rng = np.random.default_rng(20261130)

# --------------------------------------------------------------------------- #
# monthly fingerprints per pool
# --------------------------------------------------------------------------- #
df = pd.read_parquet(FRAME, columns=["timestamp", "pool_clean", "nonce", "version"])
nonce = df["nonce"].to_numpy(dtype=np.uint64)
df["bit7"] = ((nonce >> np.uint64(7)) & np.uint64(1)).astype(float)
df["low8_zero"] = ((nonce & np.uint64(0xFF)) == 0).astype(float)
df["version_rolling"] = ((df["version"].to_numpy() & 0x1FFFE000) != 0).astype(float)
df["month"] = pd.to_datetime(df["timestamp"], unit="s").dt.to_period("M").astype(str)

monthly = df.groupby(["pool_clean", "month"]).agg(
    bit7=("bit7", "mean"),
    low8_zero=("low8_zero", "mean"),
    version_rolling=("version_rolling", "mean"),
    n=("bit7", "size"),
).reset_index()
monthly = monthly[monthly["n"] >= 30]

# --------------------------------------------------------------------------- #
# ruptures change-point detection per pool (on bit7)
# --------------------------------------------------------------------------- #
cp_rows = []
for pool, g in monthly.groupby("pool_clean"):
    if len(g) < 12:
        continue
    signal = g["bit7"].to_numpy(dtype=float)
    # standardise
    s = (signal - signal.mean()) / (signal.std(ddof=1) + 1e-9)
    cps = set()
    for method_name, algo in [("PELT", rpt.Pelt(model="rbf")),
                              ("Binseg", rpt.Binseg(model="rbf")),
                              ("BottomUp", rpt.BottomUp(model="rbf"))]:
        try:
            algo.fit(s)
            if method_name == "PELT":
                bkps = algo.predict(pen=10)
            else:
                bkps = algo.predict(n_bkps=2)
            for b in bkps:
                if 0 < b < len(s):
                    cps.add(b)
        except Exception:
            pass
    # consensus: a change-point if >=2 methods agree (within 1 month)
    consensus = []
    for b in sorted(cps):
        n_agree = sum(1 for c in cps if abs(c - b) <= 1)
        if n_agree >= 2:
            consensus.append(b)
    # deduplicate
    dedup = []
    for b in consensus:
        if not dedup or b - dedup[-1] > 1:
            dedup.append(b)
    for b in dedup:
        cp_rows.append({"pool": pool, "month_idx": b,
                        "month": g.iloc[b]["month"],
                        "bit7_before": float(signal[:b].mean()),
                        "bit7_after": float(signal[b:].mean()),
                        "delta": float(signal[b:].mean() - signal[:b].mean()),
                        "n_months": len(signal)})
cp_df = pd.DataFrame(cp_rows)
cp_df.to_csv(OUT / "ADV_FORENSICS_CHANGEPOINTS.csv", index=False)

# --------------------------------------------------------------------------- #
# pywt wavelet anomaly detection per pool
# --------------------------------------------------------------------------- #
wav_rows = []
for pool, g in monthly.groupby("pool_clean"):
    if len(g) < 16:
        continue
    signal = np.array(g["bit7"].to_numpy(dtype=float))
    # reduce level for short series
    level = min(3, pywt.dwt_max_level(len(signal), pywt.Wavelet("db4").dec_len))
    if level < 1:
        continue
    coeffs = pywt.wavedec(signal, "db4", level=level, mode="symmetric")
    # detail coefficients at level 1 (highest frequency)
    d1 = coeffs[-1]
    # threshold: 3 sigma
    thr = 3 * np.std(d1)
    anomalies = np.where(np.abs(d1) > thr)[0]
    for a in anomalies:
        # map back to approximate month
        idx = min(a * 2, len(signal) - 1)
        wav_rows.append({"pool": pool, "month_idx": int(idx),
                        "month": g.iloc[idx]["month"],
                        "detail_coef": float(d1[a]),
                        "threshold": float(thr)})
wav_df = pd.DataFrame(wav_rows)
wav_df.to_csv(OUT / "ADV_FORENSICS_WAVELET.csv", index=False)

# --------------------------------------------------------------------------- #
# time-series clustering of pools by bit7 fingerprint
# --------------------------------------------------------------------------- #
# build a matrix: pool x month (pivot), fill with pool mean
pivot = monthly.pivot(index="pool_clean", columns="month", values="bit7")
# fill NaN with pool mean
pivot = pivot.apply(lambda r: r.fillna(r.mean()), axis=1)
# standardise
scaler = StandardScaler()
Xc = scaler.fit_transform(pivot.fillna(0).to_numpy())
# KMeans
best_k = 4
km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = km.fit_predict(Xc)
cluster_df = pd.DataFrame({"pool": pivot.index, "cluster": labels})
cluster_df = cluster_df.sort_values("cluster")
cluster_df.to_csv(OUT / "ADV_FORENSICS_CLUSTERS.csv", index=False)

# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
summary = {
    "n_pools_analysed": int(monthly["pool_clean"].nunique()),
    "n_consensus_change_points": int(len(cp_df)),
    "n_pools_with_cp": int(cp_df["pool"].nunique()) if len(cp_df) else 0,
    "n_wavelet_anomalies": int(len(wav_df)),
    "n_pools_with_wav": int(wav_df["pool"].nunique()) if len(wav_df) else 0,
    "n_clusters": best_k,
    "cluster_sizes": {int(k): int((labels == k).sum()) for k in range(best_k)},
    "top_cp_pools": cp_df["pool"].value_counts().head(8).to_dict() if len(cp_df) else {},
}
(OUT / "ADV_FORENSICS_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print()
print("Consensus change-points (top 15):")
print(cp_df.head(15).to_string(index=False))
print()
print("Wavelet anomalies (top 15):")
print(wav_df.head(15).to_string(index=False))
print()
print("Clusters:")
print(cluster_df.to_string(index=False))