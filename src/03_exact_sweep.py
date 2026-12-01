#!/usr/bin/env python3
"""Exact 2^32 nonce sweep for real Bitcoin headers.

For each selected real header, enumerate every 32-bit nonce and count how many
produce a double-SHA256 digest below 2^(256-b) for b in {8,12,16,20,24,28,32}.
Under a random-oracle null the expected count is 2^(32-b), independent of the
miner's scan order.  This isolates template/hash density from scan policy.
"""
from __future__ import annotations

import argparse
import json
import os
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
BIN = ROOT / "data" / "verified" / "headers_verified.bin"
BITS = (8, 12, 16, 20, 24, 28, 32)
THREADS = 256
BLOCKS = 24 * 8
CHUNK_BITS = 29
N_CHUNKS = 1 << (32 - CHUNK_BITS)

K = np.array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2], dtype=np.uint32)
IV = np.array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
               0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], dtype=np.uint32)


def rr(x, n):
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def compress_cpu(state, block):
    w = list(struct.unpack(">16I", block))
    a, b, c, d, e, f, g, h = state
    for i in range(64):
        if i >= 16:
            x = w[i - 15]; y = w[i - 2]
            w.append((w[i - 16] + (rr(x, 7) ^ rr(x, 18) ^ (x >> 3)) + w[i - 7]
                      + (rr(y, 17) ^ rr(y, 19) ^ (y >> 10))) & 0xFFFFFFFF)
        t1 = (h + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ ((~e) & g))
              + int(K[i]) + w[i]) & 0xFFFFFFFF
        t2 = ((rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & 0xFFFFFFFF
        a, b, c, d, e, f, g, h = (t1 + t2) & 0xFFFFFFFF, a, b, c, (d + t1) & 0xFFFFFFFF, e, f, g
    return tuple((x + y) & 0xFFFFFFFF for x, y in zip(state, (a, b, c, d, e, f, g, h)))


def sha256d(header: bytes) -> bytes:
    import hashlib
    return hashlib.sha256(hashlib.sha256(header).digest()).digest()


@cuda.jit(device=True, inline=True)
def _rotr(x, n):
    return uint32((x >> n) | (x << (32 - n)))


@cuda.jit(device=True, inline=True)
def _bswap(x):
    return uint32(((x & uint32(0xff)) << 24) | ((x & uint32(0xff00)) << 8)
                  | ((x >> 8) & uint32(0xff00)) | (x >> 24))


@cuda.jit(device=True)
def _compress(s, w):
    kk = cuda.const.array_like(K)
    a, b, c, d, e, f, g, h = s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]
    for i in range(64):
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
def _hash_one(mid, tail, nonce, s, w):
    for i in range(8):
        s[i] = mid[i]
    for i in range(16):
        w[i] = uint32(0)
    w[0] = tail[0]; w[1] = tail[1]; w[2] = tail[2]; w[3] = _bswap(nonce)
    w[4] = uint32(0x80000000); w[15] = uint32(640)
    _compress(s, w)
    for i in range(8):
        w[i] = s[i]
    w[8] = uint32(0x80000000)
    for i in range(9, 15):
        w[i] = uint32(0)
    w[15] = uint32(256)
    s[0] = uint32(0x6a09e667); s[1] = uint32(0xbb67ae85); s[2] = uint32(0x3c6ef372)
    s[3] = uint32(0xa54ff53a); s[4] = uint32(0x510e527f); s[5] = uint32(0x9b05688c)
    s[6] = uint32(0x1f83d9ab); s[7] = uint32(0x5be0cd19)
    _compress(s, w)


@cuda.jit
def sweep_kernel(mid, tail, offset, length, out):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    s = cuda.local.array(8, uint32)
    w = cuda.local.array(16, uint32)
    for j in range(tid, length, stride):
        nonce = uint32(offset + uint32(j))
        _hash_one(mid, tail, nonce, s, w)
        q = s[7]  # mining-relevant prefix (H7 = top 32 bits of the LE integer; 0 for the real nonce). Previously s[0] (wrong word) — see CORRECTIONS.md.
        # BITS = (8,12,16,20,24,28,32): q < 2^(32-b)
        if q < uint32(1 << 24):
            cuda.atomic.add(out, 0, 1)
        if q < uint32(1 << 20):
            cuda.atomic.add(out, 1, 1)
        if q < uint32(1 << 16):
            cuda.atomic.add(out, 2, 1)
        if q < uint32(1 << 12):
            cuda.atomic.add(out, 3, 1)
        if q < uint32(1 << 8):
            cuda.atomic.add(out, 4, 1)
        if q < uint32(1 << 4):
            cuda.atomic.add(out, 5, 1)
        if q == uint32(0):
            cuda.atomic.add(out, 6, 1)


def header_at(height: int) -> bytes:
    with BIN.open("rb") as f:
        f.seek(height * 80)
        raw = f.read(80)
    if len(raw) != 80:
        raise ValueError("short read")
    return raw


def prep_header(raw: bytes):
    midstate = np.array(compress_cpu(tuple(IV.tolist()), raw[:64]), dtype=np.uint32)
    tail = np.array(struct.unpack(">3I", raw[64:76]), dtype=np.uint32)
    nonce = int.from_bytes(raw[76:80], "little")
    return midstate, tail, nonce


def self_test() -> None:
    raw = header_at(0)
    mid, tail, nonce = prep_header(raw)
    # CPU reference for a few nonces
    for n in (0, 1, 0xFFFFFFFF, nonce):
        h = bytearray(raw); h[76:80] = n.to_bytes(4, "little")
        z = sha256d(bytes(h))
        # GPU digest is not exposed; verify the CPU midstate path instead
        block = bytes(h[:64])
        st = compress_cpu(tuple(IV.tolist()), block)
        w0, w1, w2 = struct.unpack(">3I", h[64:76])
        w = [w0, w1, w2, int.from_bytes(h[76:80], "big"), 0x80000000] + [0] * 10 + [640]
        a, b, c, d, e, f, g, hh = st
        for i in range(64):
            if i >= 16:
                x = w[i - 15]; y = w[i - 2]
                w.append((w[i - 16] + (rr(x, 7) ^ rr(x, 18) ^ (x >> 3)) + w[i - 7]
                          + (rr(y, 17) ^ rr(y, 19) ^ (y >> 10))) & 0xFFFFFFFF)
            t1 = (hh + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ ((~e) & g))
                  + int(K[i]) + w[i]) & 0xFFFFFFFF
            t2 = ((rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & 0xFFFFFFFF
            a, b, c, d, e, f, g, hh = (t1 + t2) & 0xFFFFFFFF, a, b, c, (d + t1) & 0xFFFFFFFF, e, f, g
        st2 = tuple((x + y) & 0xFFFFFFFF for x, y in zip(st, (a, b, c, d, e, f, g, hh)))
        w2nd = list(st2) + [0x80000000] + [0] * 6 + [256]
        a, b, c, d, e, f, g, hh = tuple(IV.tolist())
        for i in range(64):
            if i >= 16:
                x = w2nd[i - 15]; y = w2nd[i - 2]
                w2nd.append((w2nd[i - 16] + (rr(x, 7) ^ rr(x, 18) ^ (x >> 3)) + w2nd[i - 7]
                             + (rr(y, 17) ^ rr(y, 19) ^ (y >> 10))) & 0xFFFFFFFF)
            t1 = (hh + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ ((~e) & g))
                  + int(K[i]) + w2nd[i]) & 0xFFFFFFFF
            t2 = ((rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & 0xFFFFFFFF
            a, b, c, d, e, f, g, hh = (t1 + t2) & 0xFFFFFFFF, a, b, c, (d + t1) & 0xFFFFFFFF, e, f, g
        digest = struct.pack(">8I", *[(x + y) & 0xFFFFFFFF for x, y in zip(tuple(IV.tolist()), (a, b, c, d, e, f, g, hh))])
        assert digest == z, ("sha256d mismatch", n)
    # GPU small sweep vs hashlib
    dev_mid = cuda.to_device(mid)
    dev_tail = cuda.to_device(tail)
    out = cuda.to_device(np.zeros(7, dtype=np.int32))
    sweep_kernel[(16,), THREADS](dev_mid, dev_tail, 0, 4096, out)
    got = out.copy_to_host()
    expect = np.zeros(7, dtype=np.int64)
    for n in range(4096):
        h = bytearray(raw); h[76:80] = n.to_bytes(4, "little")
        v = int.from_bytes(sha256d(bytes(h)), "big")
        for k, b in enumerate(BITS):
            if v < (1 << (256 - b)):
                expect[k] += 1
    assert np.array_equal(got.astype(np.int64), expect), (got, expect)
    print("SELF TEST PASSED: real header, CPU/GPU, all thresholds", flush=True)


def sweep_header(raw: bytes) -> tuple[np.ndarray, dict]:
    mid, tail, nonce = prep_header(raw)
    dev_mid = cuda.to_device(mid)
    dev_tail = cuda.to_device(tail)
    out = cuda.to_device(np.zeros(7, dtype=np.int32))
    t0 = time.perf_counter()
    for chunk in range(N_CHUNKS):
        offset = np.uint32(chunk * (1 << CHUNK_BITS))
        sweep_kernel[(BLOCKS,), THREADS](dev_mid, dev_tail, offset, np.int32(1 << CHUNK_BITS), out)
        cuda.synchronize()
    dt = time.perf_counter() - t0
    return out.copy_to_host(), {"seconds": dt, "nonce": nonce}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--per-year", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--frame", default="study_frame.parquet")
    ap.add_argument("--tag", default="EXACT_SWEEP.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--year", type=int, default=0)
    ap.add_argument("--exclude-tag", default="")
    ap.add_argument("--force", action="store_true", help="ignore existing output CSV and re-run all picks")
    args = ap.parse_args()
    if not cuda.is_available():
        sys.exit("CUDA unavailable")
    self_test()
    if args.self_test:
        return

    df = pd.read_parquet(OUT / args.frame)
    if args.year:
        df = df[df["year"] == args.year].copy()
    if args.exclude_tag:
        ex_path = OUT / args.exclude_tag
        if ex_path.exists():
            ex = set(pd.read_csv(ex_path)["height"].tolist())
            df = df[~df["height"].isin(ex)].copy()
            print("excluded", len(ex), "heights from", args.exclude_tag, flush=True)
    rng = np.random.default_rng(args.seed)
    picks = []
    for year, g in df.groupby("year"):
        k = min(args.per_year, len(g))
        picks.extend(rng.choice(g["height"].to_numpy(), size=k, replace=False).tolist())
    picks = sorted(int(x) for x in picks)
    if args.limit:
        picks = picks[:args.limit]
    rows = []
    done = set()
    out_path = OUT / args.tag
    if out_path.exists() and not args.force:
        prior = pd.read_csv(out_path)
        rows = prior.to_dict("records")
        done = {int(x) for x in prior["height"].tolist()}
        print("resume: existing rows", len(rows), flush=True)
    picks = [h for h in picks if h not in done]
    print("headers", len(picks), "years", len(df["year"].unique()), flush=True)

    for i, h in enumerate(picks):
        raw = header_at(h)
        actual = sha256d(raw)
        block_hash = df.loc[df["height"] == h, "hash"].iloc[0]
        if actual[::-1].hex() != block_hash:
            raise ValueError(f"hash mismatch at {h}")
        counts, meta = sweep_header(raw)
        row = {"height": h, "year": int(df.loc[df["height"] == h, "year"].iloc[0]),
               "pool": df.loc[df["height"] == h, "pool_clean"].iloc[0],
               "nonce": meta["nonce"], "seconds": meta["seconds"]}
        for k, b in enumerate(BITS):
            obs = int(counts[k]); exp = 2.0 ** (32 - b)
            row[f"hits_{b}"] = obs
            row[f"expected_{b}"] = exp
            row[f"lift_{b}"] = obs / exp if exp > 0 else np.nan
            row[f"p_{b}"] = float(poisson.sf(obs - 1, exp)) if exp > 0 else 1.0
        rows.append(row)
        print(f"[{i+1}/{len(picks)}] height={h} year={row['year']} pool={row['pool']} "
              f"hits32={row['hits_32']} lift32={row['lift_32']:.2f} "
              f"time={row['seconds']:.1f}s", flush=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, out_path)
    out = pd.DataFrame(rows)
    print("\n32-bit summary")
    print(out[["hits_32", "expected_32", "lift_32", "p_32"]].describe().to_string())
    print("max hits_32:", int(out["hits_32"].max()), "at height", int(out.loc[out["hits_32"].idxmax(), "height"]))
    print("saved", OUT / args.tag)


if __name__ == "__main__":
    main()
