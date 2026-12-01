#!/usr/bin/env python3
"""Round-contribution experiment.

For a real header and a sample of nonces, compute SHA256d reduced to r rounds
(both compressions) for r in a grid.  Measure how much information the r-round
digest carries about the full 64-round target hit:

  AUC      : P(score_r of a full hit ranks before a non-hit)
  capture@q: fraction of full hits in the top q fraction ranked by score_r
  lift@q   : precision@q / base rate

This is a concrete, reproducible version of "how much of the work already
decides the target at round r" and does not rely on an ambiguous compiler
metric.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import cuda, uint32, uint64
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
SWEEP = STUDY / "src" / "03_exact_sweep.py"

spec = importlib.util.spec_from_file_location("sweep", SWEEP)
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)

K = sw.K
IV = sw.IV
THREADS = 256
BLOCKS = 24 * 16
ROUNDS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64)
TARGET_BITS = 12


def _rr(x, n):
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def compress_r_cpu(state, block: bytes, rounds: int):
    w = list(struct.unpack(">16I", block))
    a, b, c, d, e, f, g, h = state
    for i in range(rounds):
        if i >= 16:
            x = w[i - 15]; y = w[i - 2]
            w.append((w[i - 16] + (_rr(x, 7) ^ _rr(x, 18) ^ (x >> 3)) + w[i - 7]
                      + (_rr(y, 17) ^ _rr(y, 19) ^ (y >> 10))) & 0xFFFFFFFF)
        t1 = (h + (_rr(e, 6) ^ _rr(e, 11) ^ _rr(e, 25)) + ((e & f) ^ ((~e) & g))
              + int(K[i]) + w[i]) & 0xFFFFFFFF
        t2 = ((_rr(a, 2) ^ _rr(a, 13) ^ _rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & 0xFFFFFFFF
        a, b, c, d, e, f, g, h = (t1 + t2) & 0xFFFFFFFF, a, b, c, (d + t1) & 0xFFFFFFFF, e, f, g
    return tuple((x + y) & 0xFFFFFFFF for x, y in zip(state, (a, b, c, d, e, f, g, h)))


def sha256d_r_cpu(header: bytes, rounds: int) -> tuple[int, int]:
    # Block 1: first 64 header bytes.
    st1 = compress_r_cpu(tuple(IV.tolist()), header[:64], rounds)
    # Block 2: last 16 header bytes + padding + 640-bit length.
    block2 = header[64:80] + b"\x80" + b"\x00" * 39 + struct.pack(">Q", 640)
    st2 = compress_r_cpu(st1, block2, rounds)
    # Block 3: 32-byte digest + padding + 256-bit length.
    block3 = struct.pack(">8I", *st2) + b"\x80" + b"\x00" * 23 + struct.pack(">Q", 256)
    st3 = compress_r_cpu(tuple(IV.tolist()), block3, rounds)
    return st3[0], st3[1]


@cuda.jit(device=True, inline=True)
def _rotr(x, n):
    return uint32((x >> n) | (x << (32 - n)))


@cuda.jit(device=True, inline=True)
def _bswap(x):
    return uint32(((x & uint32(0xff)) << 24) | ((x & uint32(0xff00)) << 8)
                  | ((x >> 8) & uint32(0xff00)) | (x >> 24))


@cuda.jit(device=True)
def _compress_r(s, w, rounds):
    kk = cuda.const.array_like(K)
    a, b, c, d, e, f, g, h = s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]
    for i in range(rounds):
        j = i & 15
        if i >= 16:
            x = w[(i - 15) & 15]; y = w[(i - 2) & 15]
            w[j] = uint32(uint32(w[j] + (_rotr(x, 7) ^ _rotr(x, 18) ^ (x >> 3)))
                          + uint32(w[(i - 7) & 15] + (_rotr(y, 17) ^ _rotr(y, 19) ^ (y >> 10))))
        t1 = uint32(uint32(uint32(h + (_rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25)))
                           + ((e & f) ^ ((~e) & g))) + uint32(kk[i] + w[j]))
        t2 = uint32((_rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c)))
        h = g; g = f; f = e; e = uint32(d + t1); d = c; c = b; b = a; a = uint32(t1 + t2)
    s[0] = uint32(s[0] + a); s[1] = uint32(s[1] + b); s[2] = uint32(s[2] + c); s[3] = uint32(s[3] + d)
    s[4] = uint32(s[4] + e); s[5] = uint32(s[5] + f); s[6] = uint32(s[6] + g); s[7] = uint32(s[7] + h)


@cuda.jit(device=True)
def _hash_r(block0, tail, nonce, rounds, s, w):
    for i in range(16):
        w[i] = block0[i]
    s[0] = uint32(0x6a09e667); s[1] = uint32(0xbb67ae85)
    s[2] = uint32(0x3c6ef372); s[3] = uint32(0xa54ff53a)
    s[4] = uint32(0x510e527f); s[5] = uint32(0x9b05688c)
    s[6] = uint32(0x1f83d9ab); s[7] = uint32(0x5be0cd19)
    _compress_r(s, w, rounds)
    for i in range(16):
        w[i] = uint32(0)
    w[0] = tail[0]; w[1] = tail[1]; w[2] = tail[2]; w[3] = _bswap(nonce)
    w[4] = uint32(0x80000000); w[15] = uint32(640)
    _compress_r(s, w, rounds)
    for i in range(8):
        w[i] = s[i]
    w[8] = uint32(0x80000000)
    for i in range(9, 15):
        w[i] = uint32(0)
    w[15] = uint32(256)
    s[0] = uint32(0x6a09e667); s[1] = uint32(0xbb67ae85); s[2] = uint32(0x3c6ef372)
    s[3] = uint32(0xa54ff53a); s[4] = uint32(0x510e527f); s[5] = uint32(0x9b05688c)
    s[6] = uint32(0x1f83d9ab); s[7] = uint32(0x5be0cd19)
    _compress_r(s, w, rounds)


@cuda.jit
def round_kernel(block0, tail, start, length, rounds, out):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    s = cuda.local.array(8, uint32)
    w = cuda.local.array(16, uint32)
    for j in range(tid, length, stride):
        nonce = uint32(start + uint32(j))
        _hash_r(block0, tail, nonce, rounds, s, w)
        out[j] = (uint64(s[0]) << uint64(32)) | uint64(s[1])


def self_test() -> None:
    raw = sw.header_at(0)
    _, tail, nonce = sw.prep_header(raw)
    block0 = np.frombuffer(raw[:64], dtype=">u4").astype(np.uint32)
    for r in (1, 4, 16, 32, 64):
        for n in (0, 1, 12345, nonce):
            h = bytearray(raw); h[76:80] = n.to_bytes(4, "little")
            a, b = sha256d_r_cpu(bytes(h), r)
            if r == 64:
                expected = int.from_bytes(sw.sha256d(bytes(h))[:8], "big")
                assert (a << 32) | b == expected, ("cpu/hashlib", n)
        # GPU check
        out = cuda.to_device(np.zeros(4, dtype=np.uint64))
        round_kernel[(1,), 64](cuda.to_device(block0), cuda.to_device(tail), 0, 4, r, out)
        got = out.copy_to_host()
        for i, n in enumerate(range(4)):
            h = bytearray(raw); h[76:80] = n.to_bytes(4, "little")
            a, b = sha256d_r_cpu(bytes(h), r)
            assert int(got[i]) == (a << 32) | b, (r, n, got[i], a, b)
    print("SELF TEST PASSED: reduced-round CPU/GPU", flush=True)


def sample_scores(raw: bytes, n: int, rounds: int) -> np.ndarray:
    _, tail, _ = sw.prep_header(raw)
    block0 = np.frombuffer(raw[:64], dtype=">u4").astype(np.uint32)
    dev_block0 = cuda.to_device(block0)
    dev_tail = cuda.to_device(tail)
    out = cuda.to_device(np.zeros(n, dtype=np.uint64))
    blocks = (n + THREADS - 1) // THREADS
    round_kernel[(blocks,), THREADS](dev_block0, dev_tail, 0, n, rounds, out)
    cuda.synchronize()
    return out.copy_to_host()


def metrics(score: np.ndarray, full: np.ndarray, bits: int, qs=(0.01, 0.05, 0.10)) -> dict:
    n = len(score)
    threshold = 1 << (64 - bits)
    hits = full < threshold
    base = hits.mean()
    auc = float(roc_auc_score(hits, -score)) if hits.any() and not hits.all() else None
    out = {"n": n, "hits": int(hits.sum()), "base_rate": float(base), "auc": auc,
           "distinct_scores": int(len(np.unique(score))), "score_std": float(score.std())}
    order = np.argsort(score)
    for q in qs:
        k = max(1, int(n * q))
        sel = order[:k]
        captured = int(hits[sel].sum())
        precision = captured / k
        out[f"capture@{q}"] = captured / max(1, int(hits.sum()))
        out[f"precision@{q}"] = float(precision)
        out[f"lift@{q}"] = float(precision / base) if base > 0 else None
    rho = spearmanr(score, full, nan_policy="omit").statistic
    out["spearman_vs_full"] = float(rho) if np.isfinite(rho) else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonces", type=int, default=1 << 20)
    ap.add_argument("--headers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    if not cuda.is_available():
        sys.exit("CUDA unavailable")
    self_test()

    df = pd.read_parquet(OUT / "clean2_frame.parquet")
    rng = np.random.default_rng(args.seed)
    # three eras: 2012, 2017, 2022
    picks = []
    for y in (2012, 2017, 2022):
        g = df[df.year == y]
        if len(g):
            picks.append(int(rng.choice(g.height.to_numpy())))
    print("headers", picks, "nonces", args.nonces, flush=True)

    rows = []
    for h in picks:
        raw = sw.header_at(h)
        full = sample_scores(raw, args.nonces, 64)
        for r in ROUNDS:
            if r == 64:
                score = full
            else:
                score = sample_scores(raw, args.nonces, r)
            m = metrics(score, full, TARGET_BITS)
            m.update({"height": h, "year": int(df.loc[df.height == h, "year"].iloc[0]),
                      "rounds": r, "target_bits": TARGET_BITS})
            rows.append(m)
            print(f"h={h} r={r:2d} auc={m['auc']:.4f} capture@1%={m['capture@0.01']:.4f} "
                  f"lift@1%={m['lift@0.01']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "ROUND_CONTRIBUTION.csv", index=False)

    out = pd.DataFrame(rows)
    # aggregate across headers
    agg = out.groupby("rounds").agg(
        auc=("auc", "mean"), capture_1=("capture@0.01", "mean"),
        capture_5=("capture@0.05", "mean"), lift_1=("lift@0.01", "mean"),
        spearman=("spearman_vs_full", "mean"), hits=("hits", "sum"),
    ).reset_index()
    agg.to_csv(OUT / "ROUND_CONTRIBUTION_SUMMARY.csv", index=False)
    summary = {"target_bits": TARGET_BITS, "nonces_per_header": args.nonces,
               "headers": picks, "aggregate": agg.to_dict(orient="records")}
    (OUT / "ROUND_CONTRIBUTION_SUMMARY.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(agg.to_string(index=False))
    print("saved", OUT / "ROUND_CONTRIBUTION_SUMMARY.csv")


if __name__ == "__main__":
    main()
