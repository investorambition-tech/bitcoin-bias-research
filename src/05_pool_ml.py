#!/usr/bin/env python3
"""F7/F9: pool nonce fingerprints + time-split ML predictability.

The ML targets are nonce properties (not the hash) predicted from header
features that a miner/observer knows before the nonce is chosen.  If a model
beats the time-split baseline, a recurring behavioural pattern exists.  It is
not, by itself, evidence of a SHA-256 bias.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             log_loss, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
SPLIT = 586368
SEED = 20261127

FEATURES = [
    "year", "month", "dow", "hour", "minute", "ts_mod_3600", "ts_mod_86400",
    "version", "bits", "log2_difficulty", "height",
    "merkle_first4", "merkle_last4", "prev_first4", "prev_last4",
    "interval", "interval_abs", "bits_direction", "same_pool_as_prev",
]


def pool_fingerprints(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    known = df[df["pool_known"]].copy()
    for (pool, year), g in known.groupby(["pool_clean", "year"]):
        if len(g) < 200:
            continue
        n = g["nonce"].to_numpy(dtype=np.uint32)
        rows.append({
            "pool": pool, "year": int(year), "n": len(g),
            "median_nonce": float(np.median(n)),
            "mean_nonce": float(np.mean(n)),
            "frac_lt_2p20": float((n < (1 << 20)).mean()),
            "frac_low8_lt64": float(((n & 0xFF) < 64).mean()),
            "frac_low8_lt8": float(((n & 0xFF) < 8).mean()),
            "frac_high8_lt16": float(((n >> 24) < 16).mean()),
            "frac_lower_half": float((n < 0x80000000).mean()),
            "frac_bit6": float(((n >> 6) & 1).mean()),
        })
    return pd.DataFrame(rows)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x = x.sort_values("height").reset_index(drop=True)
    for c in FEATURES:
        if c not in x:
            continue
        if x[c].dtype == bool:
            x[c] = x[c].astype("int8")
    x["same_pool_as_prev"] = x["same_pool_as_prev"].astype("int8")
    x["interval"] = x["interval"].clip(-86400 * 30, 86400 * 30).fillna(0)
    x["interval_abs"] = x["interval_abs"].clip(0, 86400 * 30)
    return x


def run_model(df: pd.DataFrame, target: str, features: list[str], multiclass: bool) -> dict:
    tr = df[df["height"] < SPLIT]
    te = df[df["height"] >= SPLIT]
    tr = tr.dropna(subset=[target])
    te = te.dropna(subset=[target])
    Xtr = tr[features].to_numpy(dtype=np.float64)
    Xte = te[features].to_numpy(dtype=np.float64)
    ytr = tr[target].to_numpy()
    yte = te[target].to_numpy()

    # remove constant columns
    keep = [i for i in range(Xtr.shape[1]) if np.nanstd(Xtr[:, i]) > 0]
    Xtr = Xtr[:, keep]; Xte = Xte[:, keep]
    used = [features[i] for i in keep]

    model = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.1, max_leaf_nodes=31,
        early_stopping=True, validation_fraction=0.1, random_state=SEED,
        class_weight="balanced" if multiclass else None,
    )
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)
    classes = model.classes_

    if multiclass:
        acc = accuracy_score(yte, pred)
        bal = balanced_accuracy_score(yte, pred)
        baseline = float(pd.Series(yte).value_counts(normalize=True).max())
        majority = np.full_like(yte, pd.Series(ytr).mode().iloc[0])
        seen = np.isin(yte, classes)
        logloss = (float(log_loss(yte[seen], proba[seen], labels=classes))
                   if seen.any() else None)
        return {
            "target": target, "type": "multiclass", "classes": int(len(classes)),
            "n_train": len(tr), "n_test": len(te), "features": used,
            "accuracy": float(acc), "balanced_accuracy": float(bal),
            "majority_baseline": baseline,
            "majority_accuracy": float(accuracy_score(yte, majority)),
            "log_loss": logloss, "log_loss_coverage": float(seen.mean()),
            "unseen_test_classes": sorted(set(yte[~seen].tolist())),
            "model": model,
        }
    else:
        # binary: ensure proba column for positive class
        pos = list(classes).index(1) if 1 in classes else 0
        auc = roc_auc_score(yte, proba[:, pos])
        acc = accuracy_score(yte, pred)
        bal = balanced_accuracy_score(yte, pred)
        baseline = float(pd.Series(yte).value_counts(normalize=True).max())
        return {
            "target": target, "type": "binary", "n_train": len(tr), "n_test": len(te),
            "features": used, "auc": float(auc), "accuracy": float(acc),
            "balanced_accuracy": float(bal), "majority_baseline": baseline,
            "model": model,
        }


def main() -> None:
    df = pd.read_parquet(OUT / "study_frame.parquet")
    df = prepare(df)

    fp = pool_fingerprints(df)
    fp.to_csv(OUT / "POOL_FINGERPRINTS.csv", index=False)

    results = []
    importance_rows = []

    # Binary nonce targets
    n = df["nonce"].to_numpy(dtype=np.uint32)
    df["nonce_low_half"] = (n < 0x80000000).astype("int8")
    df["nonce_low8_lt128"] = ((n & 0xFF) < 128).astype("int8")
    df["nonce_high8_lt128"] = ((n >> 24) < 128).astype("int8")
    df["nonce_low8_lt16"] = ((n & 0xFF) < 16).astype("int8")
    for target in ("nonce_low_half", "nonce_low8_lt128", "nonce_high8_lt128", "nonce_low8_lt16"):
        r = run_model(df, target, FEATURES, multiclass=False)
        results.append({k: v for k, v in r.items() if k != "model"})
        # permutation importance on a 30k test subset
        tr = df[df["height"] < SPLIT]
        te = df[df["height"] >= SPLIT].sample(n=min(30000, (df["height"] >= SPLIT).sum()), random_state=SEED)
        Xte = te[r["features"]].to_numpy(dtype=np.float64)
        yte = te[target].to_numpy()
        try:
            imp = permutation_importance(r["model"], Xte, yte, n_repeats=2,
                                         random_state=SEED, scoring="roc_auc")
            for f, m, s in zip(r["features"], imp.importances_mean, imp.importances_std):
                importance_rows.append({"target": target, "feature": f,
                                         "importance": float(m), "std": float(s)})
        except Exception as e:
            importance_rows.append({"target": target, "feature": "__error__",
                                     "importance": np.nan, "std": np.nan, "error": str(e)})
        print("binary", target, results[-1], flush=True)

    # Multiclass nonce mod 16
    df["nonce_mod16"] = (df["nonce"].to_numpy() % 16).astype("int8")
    r = run_model(df, "nonce_mod16", FEATURES, multiclass=True)
    results.append({k: v for k, v in r.items() if k != "model"})
    print("multiclass nonce_mod16", {k: v for k, v in results[-1].items() if k != "features"}, flush=True)

    # Pool identity: top 10 + other, known pools only
    known = df[df["pool_known"]].copy()
    top = known["pool_clean"].value_counts().head(10).index.tolist()
    known["pool_target"] = np.where(known["pool_clean"].isin(top), known["pool_clean"], "other")
    pool_features = [f for f in FEATURES if f != "same_pool_as_prev"]
    r = run_model(known, "pool_target", pool_features, multiclass=True)
    results.append({k: v for k, v in r.items() if k != "model"})
    print("pool classifier", {k: v for k, v in results[-1].items() if k != "features"}, flush=True)

    clean = []
    for r in results:
        clean.append({k: v for k, v in r.items() if k not in ("model",)})
    (OUT / "ML_RESULTS.json").write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(importance_rows).to_csv(OUT / "ML_FEATURE_IMPORTANCE.csv", index=False)
    print("saved", OUT / "ML_RESULTS.json")


if __name__ == "__main__":
    main()
