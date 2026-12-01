#!/usr/bin/env python3
"""Linear/affine reduced-round scan.

For a real header, sample N nonces and compute the r-round SHA256d digest.
Correlate every nonce bit (32) with every digest bit (256).  Under a random
function the maximum |correlation| is ~sqrt(2 log(8192)/N).  This tests
single-bit linear (and, up to sign, affine) approximations for r=4..64.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import cuda, uint32

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
RC_PATH = STUDY / "src" / "13_round_contribution.py"

spec = importlib.util.spec_from_file_location("rc", RC_PATH)
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
sw = rc.sw

ROUNDS = (4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64)
N = 1 << 18
THREADS = 256


@cuda.jit
def digest_kernel(block0, tail, start, length, rounds, out):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    s = cuda.local.array(8, uint32)
    w = cuda.local.array(16, uint32)
    for j in range(tid, length, stride):
        nonce = uint32(start + uint32(j))
        rc._hash_r(block0, tail, nonce, rounds, s, w)
        for i in range(8):
            out[j, i] = s[i]


def digests(raw: bytes, n: int, rounds: int) -> np.ndarray:
    _, tail, _ = sw.prep_header(raw)
    block0 = np.frombuffer(raw[:64], dtype=">u4").astype(np.uint32)
    dev_b = cuda.to_device(block0)
    dev_t = cuda.to_device(tail)
    out = cuda.to_device(np.zeros((n, 8), dtype=np.uint32))
    blocks = (n + THREADS - 1) // THREADS
    digest_kernel[(blocks,), THREADS](dev_b, dev_t, 0, n, rounds, out)
    cuda.synchronize()
    return out.copy_to_host()


def bits_of_words(words: np.ndarray) -> np.ndarray:
    # words: (n, 8) uint32 -> (n, 256) float32
    n = words.shape[0]
    out = np.empty((n, 256), dtype=np.float32)
    for w in range(8):
        x = words[:, w]
        for b in range(32):
            out[:, w * 32 + b] = ((x >> b) & 1).astype(np.float32)
    return out


def main() -> None:
    if not cuda.is_available():
        sys.exit("CUDA unavailable")
    rc.self_test()
    # GPU digest check at r=64
    raw = sw.header_at(0)
    d = digests(raw, 8, 64)
    for i in range(8):
        h = bytearray(raw); h[76:80] = i.to_bytes(4, "little")
        expected = np.frombuffer(sw.sha256d(bytes(h)), dtype=">u4")
        assert np.array_equal(d[i], expected), ("digest mismatch", i)
    print("SELF TEST PASSED: digest kernel", flush=True)

    df = pd.read_parquet(OUT / "clean2_frame.parquet")
    rng = np.random.default_rng(20261127)
    picks = []
    for y in (2012, 2017, 2022):
        g = df[df.year == y]
        picks.append(int(rng.choice(g.height.to_numpy())))
    print("headers", picks, "n", N, flush=True)

    nonces = np.arange(N, dtype=np.uint32)
    X = np.empty((N, 32), dtype=np.float32)
    for b in range(32):
        X[:, b] = ((nonces >> b) & 1).astype(np.float32)
    X -= X.mean(axis=0, keepdims=True)
    xnorm = np.sqrt((X * X).sum(axis=0))

    rows = []
    for h in picks:
        raw = sw.header_at(h)
        for r in ROUNDS:
            words = digests(raw, N, r)
            Y = bits_of_words(words)
            Y -= Y.mean(axis=0, keepdims=True)
            ynorm = np.sqrt((Y * Y).sum(axis=0))
            C = (X.T @ Y) / np.outer(xnorm, ynorm).clip(min=1e-12)
            absC = np.abs(C)
            maxc = float(absC.max())
            # analytic null: corr ~ N(0, 1/N); max over 32*256
            z = maxc * np.sqrt(N)
            p_bonf = 2 * 8192 * np.exp(-0.5 * z * z)
            rows.append({"height": h, "year": int(df.loc[df.height == h, "year"].iloc[0]),
                         "rounds": r, "n": N, "max_abs_corr": maxc,
                         "z": float(z), "p_bonferroni": float(min(1.0, p_bonf)),
                         "argmax_in_bit": int(np.unravel_index(absC.argmax(), absC.shape)[0]),
                         "argmax_out_bit": int(np.unravel_index(absC.argmax(), absC.shape)[1])})
            print(f"h={h} r={r:2d} max|r|={maxc:.5f} z={z:.2f} p={min(1,p_bonf):.3g}",
                  flush=True)
        pd.DataFrame(rows).to_csv(OUT / "LINEAR_REDUCED.csv", index=False)

    out = pd.DataFrame(rows)
    agg = out.groupby("rounds").agg(max_abs_corr=("max_abs_corr", "max"),
                                    z=("z", "max"), min_p=("p_bonferroni", "min")).reset_index()
    agg.to_csv(OUT / "LINEAR_REDUCED_SUMMARY.csv", index=False)
    (OUT / "LINEAR_REDUCED_SUMMARY.json").write_text(
        json.dumps({"n": N, "headers": picks, "aggregate": agg.to_dict(orient="records")},
                   indent=2), encoding="utf-8")
    print(agg.to_string(index=False))
    print("saved", OUT / "LINEAR_REDUCED_SUMMARY.csv")


if __name__ == "__main__":
    main()
