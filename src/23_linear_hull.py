#!/usr/bin/env python3
"""Multi-bit linear hull scan at 5-6 reduced rounds.

Extends the single-bit scan to all pairs of nonce bits (496) x 256 digest
bits, and compares the maximum correlation with the single-bit maximum and a
random-function null.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
LIN_PATH = STUDY / "src" / "16_linear_reduced.py"

spec = importlib.util.spec_from_file_location("lin", LIN_PATH)
lin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lin)
sw = lin.sw

HEADERS = (733623, 466679, 203259)
ROUNDS = (5, 6)
N = 1 << 19
CHUNK = 64


def corr_matrix(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    xn = np.sqrt((Xc * Xc).sum(axis=0)).clip(min=1e-12)
    yn = np.sqrt((Yc * Yc).sum(axis=0)).clip(min=1e-12)
    return (Xc.T @ Yc) / np.outer(xn, yn)


def pair_matrix(X: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    out = np.empty((X.shape[0], len(pairs)), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        out[:, k] = (X[:, i] != X[:, j]).astype(np.float32)
    return out


def main() -> None:
    if not lin.cuda.is_available():
        sys.exit("CUDA unavailable")
    lin.rc.self_test()
    df = pd.read_parquet(OUT / "clean2_frame.parquet")
    rows = []
    for h in HEADERS:
        raw = sw.header_at(h)
        for r in ROUNDS:
            words = lin.digests(raw, N, r)
            Y = lin.bits_of_words(words)
            nonces = np.arange(N, dtype=np.uint32)
            X = np.empty((N, 32), dtype=np.float32)
            for b in range(32):
                X[:, b] = ((nonces >> b) & 1).astype(np.float32)

            C1 = corr_matrix(X, Y)
            max1 = float(np.abs(C1).max())
            i1, j1 = np.unravel_index(np.abs(C1).argmax(), C1.shape)

            pairs = [(i, j) for i in range(32) for j in range(i + 1, 32)]
            best = {"abs": -1.0, "pair": None, "out": None}
            for start in range(0, len(pairs), CHUNK):
                chunk = pairs[start:start + CHUNK]
                XP = pair_matrix(X, chunk)
                Cp = corr_matrix(XP, Y)
                idx = int(np.abs(Cp).argmax())
                a, b = np.unravel_index(idx, Cp.shape)
                val = float(abs(Cp[a, b]))
                if val > best["abs"]:
                    best = {"abs": val, "pair": chunk[a], "out": int(b),
                            "corr": float(Cp[a, b])}

            # permutation check for the best pair
            i, j = best["pair"]; ob = best["out"]
            xp = (X[:, i] != X[:, j]).astype(np.float32)
            xp -= xp.mean()
            y = Y[:, ob] - Y[:, ob].mean()
            obs = float((xp @ y) / (np.sqrt((xp * xp).sum()) * np.sqrt((y * y).sum())))
            rng = np.random.default_rng(20261129)
            cnt = 0; nullmax = 0.0
            for _ in range(2000):
                yp = rng.permutation(y)
                rr = float((xp @ yp) / (np.sqrt((xp * xp).sum()) * np.sqrt((yp * yp).sum())))
                if abs(rr) >= abs(obs): cnt += 1
                nullmax = max(nullmax, abs(rr))
            p_perm = cnt / 2000

            rows.append({
                "height": h, "rounds": r, "n": N,
                "single_max": max1, "single_pair": [int(i1), int(j1)],
                "pair_max": best["abs"], "pair_bits": [int(i), int(j)],
                "pair_out_bit": ob, "pair_corr": obs,
                "pair_perm_p": p_perm, "pair_null_max": nullmax,
                "null_single": float(np.sqrt(2 * np.log(32 * 256) / N)),
                "null_pair": float(np.sqrt(2 * np.log(496 * 256) / N)),
            })
            print(f"h={h} r={r} single={max1:.5f} pair={best['abs']:.5f} "
                  f"bits={i},{j} out={ob} p_perm={p_perm:.4f}", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "LINEAR_HULL.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "LINEAR_HULL.csv", index=False)
    (OUT / "LINEAR_HULL.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    print("saved", OUT / "LINEAR_HULL.csv")


if __name__ == "__main__":
    main()
