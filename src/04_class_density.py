#!/usr/bin/env python3
"""Exact class-density test: does SHA-256d favour certain nonce byte classes?

For a fixed real header, enumerate all 2^32 nonces.  At a 16-bit target
(q < 2^16) each low-byte class has 2^24 nonces and expected 256 wins.
At a 20-bit target (q < 2^12) each class has expected 16 wins.
This is independent of scan order: it measures the hash itself.
"""
from __future__ import annotations

import argparse
import importlib.util
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import cuda, uint32
from scipy.stats import poisson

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
def class_kernel(mid, tail, offset, length, low16, high16, low20, high20):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    s = cuda.local.array(8, uint32)
    w = cuda.local.array(16, uint32)
    for j in range(tid, length, stride):
        nonce = uint32(offset + uint32(j))
        sw._hash_one(mid, tail, nonce, s, w)
        q = sw._bswap(s[7])  # trailing word (complementary view); NOT the mining prefix (see 03)
        lo = uint32(nonce & uint32(0xFF))
        hi = uint32(nonce >> 24)
        if q < uint32(1 << 16):
            cuda.atomic.add(low16, lo, 1)
            cuda.atomic.add(high16, hi, 1)
        if q < uint32(1 << 12):
            cuda.atomic.add(low20, lo, 1)
            cuda.atomic.add(high20, hi, 1)


def sweep_classes(raw: bytes):
    mid, tail, nonce = sw.prep_header(raw)
    dev_mid = cuda.to_device(mid)
    dev_tail = cuda.to_device(tail)
    low16 = cuda.to_device(np.zeros(256, dtype=np.int32))
    high16 = cuda.to_device(np.zeros(256, dtype=np.int32))
    low20 = cuda.to_device(np.zeros(256, dtype=np.int32))
    high20 = cuda.to_device(np.zeros(256, dtype=np.int32))
    t0 = time.perf_counter()
    for chunk in range(N_CHUNKS):
        offset = np.uint32(chunk * (1 << CHUNK_BITS))
        class_kernel[(BLOCKS,), THREADS](
            dev_mid, dev_tail, offset, np.int32(1 << CHUNK_BITS),
            low16, high16, low20, high20)
        cuda.synchronize()
    dt = time.perf_counter() - t0
    return (low16.copy_to_host(), high16.copy_to_host(),
            low20.copy_to_host(), high20.copy_to_host(), nonce, dt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--headers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--frame", default="study_frame.parquet")
    args = ap.parse_args()
    if not cuda.is_available():
        sys.exit("CUDA unavailable")
    sw.self_test()

    df = pd.read_parquet(OUT / args.frame)
    rng = np.random.default_rng(args.seed)
    # stratified: one per era, 2009-2013, 2014-2018, 2019-2023
    strata = [(2009, 2013), (2014, 2018), (2019, 2023)]
    picks = []
    per = max(1, (args.headers + len(strata) - 1) // len(strata))
    for lo, hi in strata:
        g = df[(df.year >= lo) & (df.year <= hi)]
        picks.extend(rng.choice(g.height.to_numpy(), size=per, replace=False).tolist())
    picks = sorted(int(x) for x in picks)[:args.headers]
    print("headers", picks, flush=True)

    rows = []
    low16_sum = np.zeros(256, dtype=np.int64)
    high16_sum = np.zeros(256, dtype=np.int64)
    low20_sum = np.zeros(256, dtype=np.int64)
    high20_sum = np.zeros(256, dtype=np.int64)
    for i, h in enumerate(picks):
        raw = sw.header_at(h)
        l16, h16, l20, h20, nonce, dt = sweep_classes(raw)
        low16_sum += l16; high16_sum += h16; low20_sum += l20; high20_sum += h20
        row = {"height": h, "year": int(df.loc[df.height == h, "year"].iloc[0]),
               "pool": df.loc[df.height == h, "pool_clean"].iloc[0],
               "nonce": nonce, "seconds": dt,
               "low8_actual": int(nonce & 0xFF), "high8_actual": int(nonce >> 24)}
        for name, arr in [("low16", l16), ("high16", h16), ("low20", l20), ("high20", h20)]:
            row[f"{name}_min"] = int(arr.min()); row[f"{name}_max"] = int(arr.max())
            row[f"{name}_sum"] = int(arr.sum())
        rows.append(row)
        print(f"[{i+1}/{len(picks)}] h={h} time={dt:.1f}s low16_max={l16.max()} "
              f"high16_max={h16.max()}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "CLASS_DENSITY_HEADERS.csv", index=False)

    # Aggregate tests
    n = len(picks)
    results = []
    for name, arr, exp_per_header in [("low16", low16_sum, 256.0),
                                      ("high16", high16_sum, 256.0),
                                      ("low20", low20_sum, 16.0),
                                      ("high20", high20_sum, 16.0)]:
        exp = exp_per_header * n
        # subtract the known actual nonce from its class
        actual = np.zeros(256, dtype=np.int64)
        for r in rows:
            key = f"{name}_actual"
            val = r.get(key)
            if val is None:
                val = r["low8_actual"] if name.startswith("low") else r["high8_actual"]
            actual[int(val)] += 1
        corr = arr - actual
        chi = float(((corr - exp) ** 2 / exp).sum())
        # chi-square df=255; p via scipy
        from scipy.stats import chi2
        p_chi = float(chi2.sf(chi, 255))
        results.append({"class_type": name, "headers": n, "expected_per_class": exp,
                        "min": int(corr.min()), "max": int(corr.max()),
                        "mean": float(corr.mean()), "chi2": chi, "p_chi2": p_chi,
                        "max_lift": float(corr.max() / exp) if exp else None,
                        "min_lift": float(corr.min() / exp) if exp else None})
        pd.DataFrame({"class": np.arange(256), "observed": corr,
                      "expected": exp, "lift": corr / exp}).to_csv(
            OUT / f"CLASS_DENSITY_{name}.csv", index=False)
    res = pd.DataFrame(results)
    res.to_csv(OUT / "CLASS_DENSITY_SUMMARY.csv", index=False)
    print(res.to_string(index=False))
    print("saved", OUT / "CLASS_DENSITY_SUMMARY.csv")


if __name__ == "__main__":
    main()
