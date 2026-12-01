#!/usr/bin/env python3
"""Forensics: pool attribution from nonce fingerprints + change-point detection.

Builds a classifier that attributes a block to a pool from its nonce/header
fingerprints (bit7, low8, version rolling, popcount, etc.), evaluated on a
time split (train < 2022, test >= 2022).  Also reports fingerprint stability
per pool and change-points in monthly fingerprints.

This is the "research opportunity" (light #3): a publishable forensic tool and
network-health monitor, not a hash shortcut.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
FRAME = OUT / "clean2_frame.parquet"

rng = np.random.default_rng(20261130)

# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
df = pd.read_parquet(
    FRAME,
    columns=["height", "timestamp", "year", "pool_clean", "nonce", "version",
             "hour", "dow", "ts_mod_60", "nonce_popcount", "nonce_trailing_zeros",
             "nonce_lower_half", "nonce_small_20"],
)
nonce = df["nonce"].to_numpy(dtype=np.uint64)
df["bit7"] = ((nonce >> np.uint64(7)) & np.uint64(1)).astype(np.int8)
df["low8_zero"] = ((nonce & np.uint64(0xFF)) == 0).astype(np.int8)
df["low8_lt8"] = ((nonce & np.uint64(0xFF)) < 8).astype(np.int8)
df["version_rolling"] = ((df["version"].to_numpy() & 0x1FFFE000) != 0).astype(np.int8)

top_pools = df["pool_clean"].value_counts().head(15).index.tolist()
df["label"] = np.where(df["pool_clean"].isin(top_pools), df["pool_clean"], "other")

FEATURES = ["bit7", "low8_zero", "low8_lt8", "version_rolling",
            "nonce_popcount", "nonce_trailing_zeros", "nonce_lower_half",
            "nonce_small_20", "hour", "dow", "ts_mod_60"]

X = df[FEATURES].to_numpy(dtype=np.float32)
y = df["label"].to_numpy()

# --------------------------------------------------------------------------- #
# time split
# --------------------------------------------------------------------------- #
train_mask = df["year"].to_numpy() < 2022
test_mask = ~train_mask
Xtr, ytr = X[train_mask], y[train_mask]
Xte, yte = X[test_mask], y[test_mask]

clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                     max_leaf_nodes=31, random_state=42)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
acc = float(accuracy_score(yte, pred))
macro_f1 = float(f1_score(yte, pred, average="macro"))
baseline = float(pd.Series(yte).value_counts(normalize=True).max())

report = classification_report(yte, pred, output_dict=True, zero_division=0)
rep_df = pd.DataFrame(report).T
rep_df.to_csv(OUT / "FORENSICS_POOL_REPORT.csv")

# permutation importance on a subsample
sub = rng.choice(len(Xte), size=min(50000, len(Xte)), replace=False)
imp = permutation_importance(clf, Xte[sub], yte[sub], n_repeats=5, random_state=42,
                            scoring="accuracy")
imp_df = pd.DataFrame({"feature": FEATURES,
                       "importance_mean": imp.importances_mean,
                       "importance_std": imp.importances_std})
imp_df = imp_df.sort_values("importance_mean", ascending=False)
imp_df.to_csv(OUT / "FORENSICS_FEATURE_IMPORTANCE.csv", index=False)

# --------------------------------------------------------------------------- #
# fingerprint stability: per-pool monthly bit7 CV
# --------------------------------------------------------------------------- #
df["month"] = pd.to_datetime(df["timestamp"], unit="s").dt.to_period("M").astype(str)
monthly = df.groupby(["pool_clean", "month"]).agg(
    bit7_mean=("bit7", "mean"),
    low8_zero_mean=("low8_zero", "mean"),
    n=("bit7", "size"),
).reset_index()
monthly = monthly[monthly["n"] >= 50]
stability = monthly.groupby("pool_clean").agg(
    bit7_mean=("bit7_mean", "mean"),
    bit7_std=("bit7_mean", "std"),
    low8_zero_mean=("low8_zero_mean", "mean"),
    low8_zero_std=("low8_zero_mean", "std"),
    n_months=("bit7_mean", "size"),
).reset_index()
stability["bit7_cv"] = stability["bit7_std"] / stability["bit7_mean"].clip(lower=1e-6)
stability["low8_zero_cv"] = stability["low8_zero_std"] / stability["low8_zero_mean"].clip(lower=1e-6)
stability = stability.sort_values("n_months", ascending=False)
stability.to_csv(OUT / "FORENSICS_STABILITY.csv", index=False)

# --------------------------------------------------------------------------- #
# change-points: monthly fingerprints > 2 sigma from pool mean
# --------------------------------------------------------------------------- #
cp_rows = []
for pool, g in monthly.groupby("pool_clean"):
    if len(g) < 12:
        continue
    mu = g["bit7_mean"].mean()
    sd = g["bit7_mean"].std(ddof=1)
    if sd == 0 or np.isnan(sd):
        continue
    z = (g["bit7_mean"] - mu) / sd
    flagged = g[z.abs() > 2]
    for _, r in flagged.iterrows():
        cp_rows.append({"pool": pool, "month": r["month"],
                        "bit7_mean": float(r["bit7_mean"]),
                        "z": float((r["bit7_mean"] - mu) / sd),
                        "n": int(r["n"])})
cp_df = pd.DataFrame(cp_rows)
cp_df.to_csv(OUT / "FORENSICS_CHANGEPOINTS.csv", index=False)

# --------------------------------------------------------------------------- #
# random split (upper bound on per-block attribution)
# --------------------------------------------------------------------------- #
from sklearn.model_selection import train_test_split as _tts
Xtr2, Xte2, ytr2, yte2 = _tts(X, y, test_size=0.2, random_state=42, stratify=y)
clf2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                     max_leaf_nodes=31, random_state=42)
clf2.fit(Xtr2, ytr2)
pred2 = clf2.predict(Xte2)
acc_rand = float(accuracy_score(yte2, pred2))
baseline_rand = float(pd.Series(yte2).value_counts(normalize=True).max())
summary = {
    "n_train": int(train_mask.sum()),
    "n_test": int(test_mask.sum()),
    "n_classes": int(len(np.unique(y))),
    "baseline_accuracy": baseline,
    "accuracy": acc,
    "macro_f1": macro_f1,
    "lift_over_baseline": acc / baseline,
    "random_split_accuracy": acc_rand,
    "random_split_baseline": baseline_rand,
    "random_split_lift": acc_rand / baseline_rand,
    "top_features": imp_df.head(8).to_dict(orient="records"),
    "n_change_points": int(len(cp_df)),
    "n_pools_with_cp": int(cp_df["pool"].nunique()) if len(cp_df) else 0,
    "top5_stable_pools": stability.head(5)[["pool_clean", "bit7_mean", "bit7_cv",
                                           "low8_zero_mean", "low8_zero_cv",
                                           "n_months"]].to_dict(orient="records"),
}
(OUT / "FORENSICS_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(f"baseline acc = {baseline:.4f}")
print(f"model acc    = {acc:.4f}  (lift {acc/baseline:.2f}x)")
print(f"macro F1     = {macro_f1:.4f}")
print()
print("Top features:")
print(imp_df.to_string(index=False))
print()
print(f"change-points: {len(cp_df)} across {cp_df['pool'].nunique() if len(cp_df) else 0} pools")
print()
print("Most stable pools (by bit7 CV):")
print(stability.sort_values("bit7_cv").head(8).to_string(index=False))