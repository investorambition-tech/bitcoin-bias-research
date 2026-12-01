#!/usr/bin/env python3
"""cvc5 pilot for reduced-round SHA256d (4-6 rounds), target 16 bits."""
from __future__ import annotations

import importlib.util
import json
import struct
import time
from pathlib import Path

import cvc5
import pandas as pd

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

tm = cvc5.TermManager()
solver = cvc5.Solver(tm)
solver.setLogic("QF_BV")
solver.setOption("produce-models", "true")
solver.setOption("tlimit-per", str(TIMEOUT_MS))

BV32 = tm.mkBitVectorSort(32)


def C(x):
    return tm.mkBitVector(32, int(x))


def add(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = tm.mkTerm(cvc5.Kind.BITVECTOR_ADD, out, x)
    return out


def xor(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = tm.mkTerm(cvc5.Kind.BITVECTOR_XOR, out, x)
    return out


def band(a, b):
    return tm.mkTerm(cvc5.Kind.BITVECTOR_AND, a, b)


def bnot(a):
    return tm.mkTerm(cvc5.Kind.BITVECTOR_NOT, a)


def lshr(a, n):
    return tm.mkTerm(cvc5.Kind.BITVECTOR_LSHR, a, C(n))


def rotr(a, n):
    return tm.mkTerm(tm.mkOp(cvc5.Kind.BITVECTOR_ROTATE_RIGHT, n), a)


def extract(a, hi, lo):
    return tm.mkTerm(tm.mkOp(cvc5.Kind.BITVECTOR_EXTRACT, hi, lo), a)


def compress(s, w, rounds):
    a, b, c, d, e, f, g, h = s
    ww = list(w)
    for i in range(rounds):
        if i >= 16:
            x = ww[i - 15]; y = ww[i - 2]
            ww.append(add(ww[i - 16], xor(rotr(x, 7), rotr(x, 18), lshr(x, 3)),
                          ww[i - 7], xor(rotr(y, 17), rotr(y, 19), lshr(y, 10))))
        t1 = add(h, xor(rotr(e, 6), rotr(e, 11), rotr(e, 25)),
                 xor(band(e, f), band(bnot(e), g)), C(K[i]), ww[i])
        t2 = add(xor(rotr(a, 2), rotr(a, 13), rotr(a, 22)),
                 xor(band(a, b), band(a, c), band(b, c)))
        a, b, c, d, e, f, g, h = add(t1, t2), a, b, c, add(d, t1), e, f, g
    return [add(s[i], v) for i, v in enumerate((a, b, c, d, e, f, g, h))]


def solve(header: bytes, rounds: int, bits: int = 16):
    block0 = list(struct.unpack(">16I", header[:64]))
    tail = list(struct.unpack(">3I", header[64:76]))
    nonce = tm.mkConst(BV32, "nonce")
    nb = tm.mkTerm(cvc5.Kind.BITVECTOR_CONCAT,
                   extract(nonce, 7, 0), extract(nonce, 15, 8),
                   extract(nonce, 23, 16), extract(nonce, 31, 24))
    s1 = compress([C(x) for x in IV], [C(x) for x in block0], rounds)
    w2 = [C(tail[0]), C(tail[1]), C(tail[2]), nb, C(0x80000000)] + [C(0)] * 10 + [C(640)]
    s2 = compress(s1, w2, rounds)
    w3 = list(s2) + [C(0x80000000)] + [C(0)] * 6 + [C(256)]
    s3 = compress([C(x) for x in IV], w3, rounds)
    target = tm.mkTerm(cvc5.Kind.EQUAL, extract(s3[0], 31, 32 - bits), tm.mkBitVector(bits, 0))
    solver.push()
    solver.assertFormula(target)
    t0 = time.perf_counter()
    res = solver.checkSat()
    dt = time.perf_counter() - t0
    out = {"rounds": rounds, "bits": bits, "status": str(res), "seconds": dt}
    if res.isSat():
        val = solver.getValue(nonce)
        txt = str(val)
        # #b... or #x...
        if txt.startswith("#b"):
            n = int(txt[2:], 2)
        elif txt.startswith("#x"):
            n = int(txt[2:], 16)
        else:
            n = int(txt)
        out["nonce"] = n
        h = bytearray(header); h[76:80] = n.to_bytes(4, "little")
        a, b = rc.sha256d_r_cpu(bytes(h), rounds)
        out["verified"] = bool((a >> (32 - bits)) == 0)
    solver.pop()
    return out


def main() -> None:
    df = pd.read_parquet(OUT / "clean2_frame.parquet")
    h = int(df[df.year == 2017].height.iloc[0])
    header = sw.header_at(h)
    rows = []
    for r in (4, 5, 6):
        print("cvc5 r", r, flush=True)
        row = solve(header, r)
        row["header_height"] = h
        rows.append(row)
        print(row, flush=True)
        (OUT / "BACKWARD_CVC5.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
