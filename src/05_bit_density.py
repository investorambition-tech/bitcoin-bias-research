#!/usr/bin/env python3
"""Exact bit-level and mod-16 density test at a 16-bit target.

Enumerates all 2^32 nonces for a few real headers and counts, among the
q < 2^16 winners, how often each nonce bit is 1 and each nonce mod 16 class
occurs.  Under a random oracle both are uniform.  This is scan-policy-free.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import cuda, uint32
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT
OUT = STUDY / "results"
SWEEP = STUDY / "src" / "03_exact_sweep.py"

spec = importlib.util.spec_from_file_location("sweep", SWEEP)
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)

THREADS = 256
BLOCKS = 24 * 8
CHUNK_BITS = 29
N_CHUNKS = 1 << (32 - CHUNK_BITS)


@cuda.jit
def bit_kernel(mid, tail, offset, length, ones, mod16, total):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    s = cuda.local.array(8, uint32)
    w = cuda.local.array(16, uint32)
    for j in range(tid, length, stride):
        nonce = uint32(offset + uint32(j))
        sw._hash_one(mid, tail, nonce, s, w)
        q = sw._bswap(s[7])  # trailing word (complementary view); NOT the mining prefix (see 03)
        if q < uint32(1 << 16):
            cuda.atomic.add(total, 0, 1)
            cuda.atomic.add(mod16, nonce & uint32(15), 1)
            for b in range(32):
                if (nonce >> b) & uint32(1):
                    cuda.atomic.add(ones, b, 1)


def sweep_bits(raw: bytes):
    mid, tail, nonce = sw.prep_header(raw)
    dev_mid = cuda.to_device(mid)
    dev_tail = cuda.to_device(tail)
    ones = cuda.to_device(np.zeros(32, dtype=np.int32))
    mod16 = cuda.to_device(np.zeros(16, dtype=np.int32))
    total = cuda.to_device(np.zeros(1, dtype=np.int32))
    t0 = time.perf_counter()
    for chunk in range(N_CHUNKS):
        offset = np.uint32(chunk * (1 << CHUNK_BITS))
        bit_kernel[(BLOCKS,), THREADS](dev_mid, dev_tail, offset,
                                       np.int32(1 << CHUNK_BITS), ones, mod16, total)
        cuda.synchronize()
    dt = time.perf_counter() - t0
    return ones.copy_to_host(), mod16.copy_to_host(), int(total.copy_to_host()[0]), nonce, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--headers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--frame", default="study_frame.parquet")
    args = ap.parse_args()
    if not cuda.is_available():
        sys.exit("CUDA unavailable")
    sw.self_test()
    df = pd.read_parquet(OUT / args.frame)
    rng = np.random.default_rng(args.seed)
    picks = sorted(int(x) for x in rng.choice(df.height.to_numpy(), size=args.headers, replace=False))
    print("headers", picks, flush=True)

    ones_sum = np.zeros(32, dtype=np.int64)
    mod_sum = np.zeros(16, dtype=np.int64)
    total_sum = 0
    rows = []
    for i, h in enumerate(picks):
        raw = sw.header_at(h)
        ones, mod16, total, nonce, dt = sweep_bits(raw)
        ones_sum += ones; mod_sum += mod16; total_sum += total
        actual = np.array([(nonce >> b) & 1 for b in range(32)], dtype=int)
        rows.append({"height": h, "year": int(df.loc[df.height == h, "year"].iloc[0]),
                     "total_wins_16": total, "seconds": dt,
                     "actual_nonce": nonce})
        print(f"[{i+1}/{len(picks)}] h={h} wins={total} time={dt:.1f}s", flush=True)

    # subtract the known actual nonce from bit and mod counts
    actual_bits = np.zeros(32, dtype=np.int64)
    actual_mod = np.zeros(16, dtype=np.int64)
    for h in picks:
        # recover actual nonce from raw
        raw = sw.header_at(int(h)); n = int.from_bytes(raw[76:80], "little")
        for b in range(32):
            actual_bits[b] += (n >> b) & 1
        actual_mod[n & 15] += 1
    ones_corr = ones_sum - actual_bits
    mod_corr = mod_sum - actual_mod
    total_corr = total_sum - len(picks)

    exp_bit = total_corr / 2
    chi_bits = float(((ones_corr - exp_bit) ** 2 / exp_bit).sum())
    p_bits = float(chi2.sf(chi_bits, 31))
    exp_mod = total_corr / 16
    chi_mod = float(((mod_corr - exp_mod) ** 2 / exp_mod).sum())
    p_mod = float(chi2.sf(chi_mod, 15))

    pd.DataFrame({"bit": np.arange(32), "ones": ones_corr, "expected": exp_bit,
                  "lift": ones_corr / exp_bit}).to_csv(OUT / "BIT_DENSITY.csv", index=False)
    pd.DataFrame({"mod16": np.arange(16), "count": mod_corr, "expected": exp_mod,
                  "lift": mod_corr / exp_mod}).to_csv(OUT / "MOD16_DENSITY.csv", index=False)
    summary = {
        "headers": len(picks), "total_wins_16": total_corr,
        "bit_chi2": chi_bits, "bit_p": p_bits,
        "bit_max_lift": float((ones_corr / exp_bit).max()),
        "bit_min_lift": float((ones_corr / exp_bit).min()),
        "mod16_chi2": chi_mod, "mod16_p": p_mod,
        "mod16_max_lift": float((mod_corr / exp_mod).max()),
        "mod16_min_lift": float((mod_corr / exp_mod).min()),
    }
    pd.DataFrame([summary]).to_csv(OUT / "BIT_MOD16_SUMMARY.csv", index=False)
    print(summary)
    print("saved", OUT)


if __name__ == "__main__":
    main()
