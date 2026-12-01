#!/usr/bin/env python3
"""Backward-propagation pilot with z3 on reduced-round SHA256d.

The solver is given the target prefix and asked for a nonce; it reasons
backward through the ARX constraints.  This is a feasibility pilot, not a
custom GPU filter.  Full 64 rounds is expected to time out.
"""
from __future__ import annotations

import importlib.util
import json
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd
import z3

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
RC_PATH = STUDY / "src" / "13_round_contribution.py"

spec = importlib.util.spec_from_file_location("rc", RC_PATH)
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
sw = rc.sw

K = [int(x) for x in sw.K]
IV = [int(x) for x in sw.IV.tolist()]
BITS = 16
TIMEOUT_MS = 60000


def ror(x, n):
    return z3.RotateRight(x, n)


def compress(s, w, rounds):
    a, b, c, d, e, f, g, h = s
    ww = list(w)
    for i in range(rounds):
        if i >= 16:
            x = ww[i - 15]; y = ww[i - 2]
            ww.append(ww[i - 16] + (ror(x, 7) ^ ror(x, 18) ^ z3.LShR(x, 3))
                      + ww[i - 7] + (ror(y, 17) ^ ror(y, 19) ^ z3.LShR(y, 10)))
        t1 = h + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + ww[i]
        t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))
        a, b, c, d, e, f, g, h = t1 + t2, a, b, c, d + t1, e, f, g
    return [s[i] + v for i, v in enumerate((a, b, c, d, e, f, g, h))]


def solve(header: bytes, rounds: int, bits: int):
    block0 = list(struct.unpack(">16I", header[:64]))
    tail = list(struct.unpack(">3I", header[64:76]))
    nonce = z3.BitVec("nonce", 32)
    # bswap(nonce)
    nb = z3.Concat(z3.Extract(7, 0, nonce), z3.Extract(15, 8, nonce),
                   z3.Extract(23, 16, nonce), z3.Extract(31, 24, nonce))
    # first compression
    s1 = compress([z3.BitVecVal(x, 32) for x in IV], [z3.BitVecVal(x, 32) for x in block0], rounds)
    w2 = [z3.BitVecVal(tail[0], 32), z3.BitVecVal(tail[1], 32), z3.BitVecVal(tail[2], 32), nb,
          z3.BitVecVal(0x80000000, 32)] + [z3.BitVecVal(0, 32)] * 10 + [z3.BitVecVal(640, 32)]
    s2 = compress(s1, w2, rounds)
    w3 = list(s2) + [z3.BitVecVal(0x80000000, 32)] + [z3.BitVecVal(0, 32)] * 6 + [z3.BitVecVal(256, 32)]
    s3 = compress([z3.BitVecVal(x, 32) for x in IV], w3, rounds)
    target = z3.Extract(31, 32 - bits, s3[0]) == 0
    solver = z3.Solver()
    solver.set(timeout=TIMEOUT_MS)
    solver.add(target)
    t0 = time.perf_counter()
    res = solver.check()
    dt = time.perf_counter() - t0
    out = {"height": int.from_bytes(header[:4], "little"), "rounds": rounds, "bits": bits,
           "status": str(res), "seconds": dt, "timeout_ms": TIMEOUT_MS}
    if res == z3.sat:
        m = solver.model()
        n = m.eval(nonce).as_long()
        out["nonce"] = int(n)
        h = bytearray(header); h[76:80] = n.to_bytes(4, "little")
        # verify with the reduced-round CPU reference
        a, b = rc.sha256d_r_cpu(bytes(h), rounds)
        out["verified"] = bool((a >> (32 - bits)) == 0)
    return out


def main() -> None:
    df = pd.read_parquet(OUT / "clean2_frame.parquet")
    h = int(df[df.year == 2017].height.iloc[0])
    header = sw.header_at(h)
    rows = []
    for r in (4, 6, 8, 12, 16):
        print("solving r", r, flush=True)
        row = solve(header, r, BITS)
        row["header_height"] = h
        rows.append(row)
        print(row, flush=True)
        (OUT / "BACKWARD_Z3.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
