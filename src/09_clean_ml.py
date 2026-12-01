#!/usr/bin/env python3
"""Cleaned F9: time-split ML with BiasWeight sample weights on BiasCompleteSupport rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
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


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df.sort_values("height").reset_index(drop=True).copy()
    x["same_pool_as_prev"] = x["same_pool_as_prev"].astype("int8")
    x["interval"] = x["interval"].clip(-86400 * 30, 86400 * 30).fillna(0)
    x["interval_abs"] = x["interval_abs"].clip(0, 86400 * 30)
    return x


def run_model(df: pd.DataFrame, target: str, features: list[str], multiclass: bool,
              weight_col: str) -> dict:
    tr = df[df["height"] < SPLIT].dropna(subset=[target])
    te = df[df["height"] >= SPLIT].dropna(subset=[target])
    Xtr = tr[features].to_numpy(dtype=np.float64)
    Xte = te[features].to_numpy(dtype=np.float64)
    ytr = tr[target].to_numpy(); yte = te[target].to_numpy()
    wtr = tr[weight_col].to_numpy(); wte = te[weight_col].to_numpy()
    keep = [i for i in range(Xtr.shape[1]) if np.nanstd(Xtr[:, i]) > 0]
    Xtr = Xtr[:, keep]; Xte = Xte[:, keep]
    used = [features[i] for i in keep]

    model = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.1, max_leaf_nodes=31,
        early_stopping=True, validation_fraction=0.1, random_state=SEED,
    )
    model.fit(Xtr, ytr, sample_weight=wtr)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)
    classes = model.classes_

    if multiclass:
        acc = accuracy_score(yte, pred, sample_weight=wte)
        bal = balanced_accuracy_score(yte, pred, sample_weight=wte)
        maj = pd.Series(ytr).value_counts(normalize=True).idxmax()
        maj_pred = np.full_like(yte, maj)
        seen = np.isin(yte, classes)
        ll = (float(log_loss(yte[seen], proba[seen], labels=classes, sample_weight=wte[seen]))
              if seen.any() else None)
        return {"target": target, "type": "multiclass", "classes": int(len(classes)),
                "n_train": len(tr), "n_test": len(te), "features": used,
                "accuracy": float(acc), "balanced_accuracy": float(bal),
                "majority_accuracy": float(accuracy_score(yte, maj_pred, sample_weight=wte)),
                "log_loss": ll, "log_loss_coverage": float(seen.mean()),
                "unseen_test_classes": sorted(set(yte[~seen].tolist())),
                "model": model}
    pos = list(classes).index(1) if 1 in classes else 0
    auc = roc_auc_score(yte, proba[:, pos], sample_weight=wte)
    acc = accuracy_score(yte, pred, sample_weight=wte)
    bal = balanced_accuracy_score(yte, pred, sample_weight=wte)
    maj = pd.Series(ytr).value_counts(normalize=True).idxmax()
    maj_pred = np.full_like(yte, maj)
    return {"target": target, "type": "binary", "n_train": len(tr), "n_test": len(te),
            "features": used, "auc": float(auc), "accuracy": float(acc),
            "balanced_accuracy": float(bal),
            "majority_accuracy": float(accuracy_score(yte, maj_pred, sample_weight=wte)),
            "model": model}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="clean_frame.parquet")
    ap.add_argument("--weight", default="BiasWeight")
    ap.add_argument("--tag", default="CLEAN_ML_RESULTS.json")
    args = ap.parse_args()
    df = prepare(pd.read_parquet(OUT / args.frame))
    n = df["nonce"].to_numpy(dtype=np.uint32)
    df["nonce_low_half"] = (n < 0x80000000).astype("int8")
    df["nonce_low8_lt128"] = ((n & 0xFF) < 128).astype("int8")
    df["nonce_high8_lt128"] = ((n >> 24) < 128).astype("int8")
    df["nonce_low8_lt16"] = ((n & 0xFF) < 16).astype("int8")
    df["nonce_mod16"] = (n % 16).astype("int8")

    results = []
    for target in ("nonce_low_half", "nonce_low8_lt128", "nonce_high8_lt128", "nonce_low8_lt16"):
        r = run_model(df, target, FEATURES, multiclass=False, weight_col=args.weight)
        results.append({k: v for k, v in r.items() if k != "model"})
        print("binary", target, results[-1], flush=True)

    r = run_model(df, "nonce_mod16", FEATURES, multiclass=True, weight_col=args.weight)
    results.append({k: v for k, v in r.items() if k != "model"})
    print("multiclass", results[-1], flush=True)

    known = df[df["pool_known"]].copy()
    top = known["pool_clean"].value_counts().head(10).index.tolist()
    known["pool_target"] = np.where(known["pool_clean"].isin(top), known["pool_clean"], "other")
    pool_features = [f for f in FEATURES if f != "same_pool_as_prev"]
    r = run_model(known, "pool_target", pool_features, multiclass=True, weight_col=args.weight)
    results.append({k: v for k, v in r.items() if k != "model"})
    print("pool", results[-1], flush=True)

    (OUT / args.tag).write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT / args.tag)


if __name__ == "__main__":
    main()
