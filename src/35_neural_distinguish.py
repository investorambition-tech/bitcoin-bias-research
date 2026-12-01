#!/usr/bin/env python3
"""Bounded neural-distinguisher feasibility test for reduced-round SHA-256d.

Standard differential distinguisher:
  - For a fixed input difference Δ, compute output difference for cipher pairs.
  - Train a classifier to distinguish cipher output differences from random.
Accuracy > 0.5 (with CI) suggests a detectable bias.
This is a *feasibility* test, not a claim of a 64-round break.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"

spec = importlib.util.spec_from_file_location("lin", STUDY / "src" / "16_linear_reduced.py")
lin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lin)

spec2 = importlib.util.spec_from_file_location("sw", STUDY / "src" / "03_exact_sweep.py")
sw = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(sw)


def make_diff_dataset(bits: np.ndarray, delta: int, n_samples: int | None = None) -> np.ndarray:
    """Output-difference vectors (0/1) for valid nonce pairs."""
    N = bits.shape[0]
    nonces = np.arange(N, dtype=np.uint32)
    paired = nonces ^ np.uint32(delta)
    valid = paired < N
    n = nonces[valid]
    m = n.shape[0]
    if n_samples is not None and n_samples < m:
        idx = np.random.default_rng(12345).choice(m, size=n_samples, replace=False)
        n = n[idx]
    diff = (bits[n].astype(np.uint8) ^ bits[n ^ np.uint32(delta)].astype(np.uint8))
    return diff


def train_one(X: np.ndarray, y: np.ndarray, model_name: str) -> dict:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    if model_name == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                            solver="adam", max_iter=30, random_state=42,
                            early_stopping=True, validation_fraction=0.1,
                            n_iter_no_change=5)
    else:
        clf = LogisticRegression(max_iter=200, n_jobs=-1)
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    dt = time.perf_counter() - t0
    acc = float(clf.score(Xte, yte))
    # Wilson-ish CI for accuracy
    n = len(yte)
    se = (acc * (1 - acc) / n) ** 0.5
    return {"model": model_name, "n_train": len(ytr), "n_test": n,
            "accuracy": acc, "ci95": [acc - 1.96 * se, acc + 1.96 * se],
            "train_seconds": dt}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--header", type=int, default=733623)
    ap.add_argument("--rounds", type=int, nargs="+", default=[4, 5, 6])
    ap.add_argument("--n", type=int, default=1 << 17)
    ap.add_argument("--deltas", type=int, nargs="+", default=[1, 1 << 7, 1 << 16])
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--models", nargs="+", default=["logreg", "mlp"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.rounds = [4]
        args.deltas = [1]
        args.n = 1 << 14
        args.samples = 5000
        args.models = ["logreg"]

    if not lin.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    lin.rc.self_test()

    raw = sw.header_at(args.header)
    rng = np.random.default_rng(20261130)
    results = []

    for r in args.rounds:
        t0 = time.perf_counter()
        D = lin.digests(raw, args.n, r)
        bits = lin.bits_of_words(D).astype(np.uint8)
        print(f"[gen] r={r} n={args.n} digest_time={time.perf_counter()-t0:.1f}s", flush=True)

        for delta in args.deltas:
            diff = make_diff_dataset(bits, delta, n_samples=args.samples)
            m = diff.shape[0]
            X = diff.reshape(m, -1).astype(np.float32)
            # Random baseline with same dimension and count
            Xr = rng.integers(0, 2, size=(m, 256), dtype=np.uint8).astype(np.float32)
            Xall = np.vstack([X, Xr])
            yall = np.concatenate([np.ones(m, dtype=np.int8), np.zeros(m, dtype=np.int8)])
            # shuffle
            perm = rng.permutation(len(yall))
            Xall = Xall[perm]
            yall = yall[perm]

            for model_name in args.models:
                res = train_one(Xall, yall, model_name)
                res.update({"rounds": r, "delta": int(delta), "n_pairs": int(m)})
                results.append(res)
                print(f"[train] r={r} delta={delta} model={model_name} "
                      f"acc={res['accuracy']:.4f} CI={res['ci95'][0]:.4f}-{res['ci95'][1]:.4f} "
                      f"time={res['train_seconds']:.1f}s", flush=True)
                pd.DataFrame(results).to_csv(OUT / "NEURAL_DISTINGUISH.csv", index=False)

    out = pd.DataFrame(results)
    out.to_csv(OUT / "NEURAL_DISTINGUISH.csv", index=False)
    print("\nSummary:")
    print(out[["rounds", "delta", "model", "accuracy", "ci95", "n_pairs"]].to_string(index=False))
    print("saved", OUT / "NEURAL_DISTINGUISH.csv")
    # Save full JSON
    (OUT / "NEURAL_DISTINGUISH.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
