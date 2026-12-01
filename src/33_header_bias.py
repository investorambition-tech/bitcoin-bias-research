#!/usr/bin/env python3
"""Header-bias search (Option A).

Generate synthetic Bitcoin-like headers, rank them by reduced-round weakness
(linear max, differential HD shift, cvc5 solve time), then exact-enumerate the
weakest and strongest groups and compare their 24/32-bit densities to real headers.

This is an attempt to find a *header* (not nonce) with a stable shortcut.
It does NOT claim a 50% reduction; a 1.1-1.5x effect would already be notable.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"

# Reuse existing helpers
spec = importlib.util.spec_from_file_location("sw", STUDY / "src" / "03_exact_sweep.py")
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)

spec2 = importlib.util.spec_from_file_location("lin", STUDY / "src" / "16_linear_reduced.py")
lin = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(lin)

C5_PATH = STUDY / "src" / "25_backward_cvc5.py"
spec3 = importlib.util.spec_from_file_location("c5", C5_PATH)
c5 = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(c5)


def make_header(rng: np.random.Generator, bits: bytes) -> bytes:
    """Random 80-byte header with a fixed bits field and nonce=0."""
    raw = bytearray(80)
    raw[0:4] = rng.bytes(4)      # version
    raw[4:36] = rng.bytes(32)    # prevhash
    raw[36:68] = rng.bytes(32)   # merkle
    raw[68:72] = rng.bytes(4)    # timestamp
    raw[72:76] = bits            # bits (fixed)
    raw[76:80] = b"\x00" * 4    # nonce (overwritten by sweep)
    return bytes(raw)


def screen_header(raw: bytes, n: int) -> dict:
    """Fast reduced-round metrics at r=5."""
    words = lin.digests(raw, n, 5)
    Y = lin.bits_of_words(words)
    nonces = np.arange(n, dtype=np.uint32)
    X = np.empty((n, 32), dtype=np.float32)
    for b in range(32):
        X[:, b] = ((nonces >> b) & 1).astype(np.float32)
    X -= X.mean(axis=0, keepdims=True)
    xn = np.sqrt((X * X).sum(axis=0)).clip(min=1e-12)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    yn = np.sqrt((Yc * Yc).sum(axis=0)).clip(min=1e-12)
    C = (X.T @ Yc) / np.outer(xn, yn)
    linear_max = float(np.abs(C).max()) if np.isfinite(C).any() else 0.0

    hd = (Y[0::2] != Y[1::2]).sum(axis=1)
    mean_hd = float(hd.mean())
    shift = mean_hd - 128.0
    return {"linear_max": linear_max, "diff_mean_hd": mean_hd,
            "diff_shift": shift, "abs_shift": abs(shift)}


def zscore(x: np.ndarray) -> np.ndarray:
    s = x.std(ddof=1)
    if s == 0 or not np.isfinite(s):
        return np.zeros_like(x)
    return (x - x.mean()) / s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-headers", type=int, default=1000)
    ap.add_argument("--screen-n", type=int, default=1 << 16)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--cvc5-top", type=int, default=100)
    ap.add_argument("--exact-groups", type=int, default=50)
    ap.add_argument("--real-samples", type=int, default=50)
    ap.add_argument("--skip-cvc5", action="store_true")
    ap.add_argument("--skip-exact", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_headers = min(args.n_headers, 20)
        args.cvc5_top = 0
        args.exact_groups = 0
        args.real_samples = 0

    if not lin.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    lin.rc.self_test()

    rng = np.random.default_rng(args.seed)
    bits = sw.header_at(0)[72:76]
    rows = []
    t0 = time.perf_counter()
    for i in range(args.n_headers):
        raw = make_header(rng, bits)
        m = screen_header(raw, args.screen_n)
        rows.append({"header_id": i, "raw_hex": raw.hex(), **m})
        if (i + 1) % 50 == 0 or i == args.n_headers - 1:
            print(f"[screen] {i+1}/{args.n_headers} "
                  f"lin={m['linear_max']:.4f} shift={m['diff_shift']:+.3f} "
                  f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df["z_lin"] = zscore(df["linear_max"].to_numpy())
    df["z_shift"] = zscore(df["abs_shift"].to_numpy())
    df["composite"] = df["z_lin"] + df["z_shift"]
    df = df.sort_values("composite", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    out_screen = OUT / "HEADER_BIAS_SCREEN.csv"
    df.to_csv(out_screen, index=False)
    print("saved", out_screen, "rows", len(df))

    # Optional cvc5 timing for the most suspicious headers
    if not args.skip_cvc5 and args.cvc5_top > 0:
        top = df.head(args.cvc5_top).copy()
        c_rows = []
        for j, r in top.iterrows():
            raw = bytes.fromhex(r["raw_hex"])
            c5.solver = c5.cvc5.Solver(c5.tm)
            c5.solver.setLogic("QF_BV")
            c5.solver.setOption("produce-models", "true")
            c5.solver.setOption("tlimit-per", "60000")
            res = c5.solve(raw, 6, 16)
            c_rows.append({"header_id": int(r["header_id"]), "rank": int(r["rank"]),
                          "composite": float(r["composite"]),
                          "cvc5_status": res["status"],
                          "cvc5_seconds": float(res["seconds"]),
                          "verified": res.get("verified")})
            print(f"[cvc5] {j+1}/{len(top)} id={r['header_id']} "
                  f"{res['status']} {res['seconds']:.1f}s", flush=True)
            pd.DataFrame(c_rows).to_csv(OUT / "HEADER_BIAS_CVC5.csv", index=False)
        cdf = pd.DataFrame(c_rows)
        cdf.to_csv(OUT / "HEADER_BIAS_CVC5.csv", index=False)
        # Lower solve time / sat => weaker; combine into a new score
        df = df.merge(cdf[["header_id", "cvc5_seconds", "cvc5_status"]],
                      on="header_id", how="left")
        df["cvc5_weak"] = (60.0 - df["cvc5_seconds"].fillna(60.0)) / 60.0
        df["cvc5_weak"] = df["cvc5_weak"].fillna(0.0)
        df["composite2"] = df["composite"] + df["cvc5_weak"]
        df = df.sort_values("composite2", ascending=False).reset_index(drop=True)
        df.to_csv(out_screen, index=False)
        print("updated screen with cvc5 scores")

    if args.skip_exact or args.exact_groups <= 0:
        print("DONE (screening only)")
        return

    # Exact enumeration: weakest vs strongest synthetic + real headers
    weak_ids = df.head(args.exact_groups)["header_id"].tolist()
    strong_ids = df.tail(args.exact_groups)["header_id"].tolist()
    weak_raw = {int(r["header_id"]): bytes.fromhex(r["raw_hex"])
                for _, r in df.iterrows() if int(r["header_id"]) in weak_ids}
    strong_raw = {int(r["header_id"]): bytes.fromhex(r["raw_hex"])
                  for _, r in df.iterrows() if int(r["header_id"]) in strong_ids}

    real_df = pd.read_parquet(STUDY / "results" / "clean2_frame.parquet")
    real_heights = sorted(int(x) for x in
                         real_df["height"].sample(args.real_samples, random_state=args.seed).tolist())
    real_raw = {h: sw.header_at(h) for h in real_heights}

    groups = [("weak", weak_raw), ("strong", strong_raw),
              ("real", real_raw)]
    exact_rows = []
    for gname, rawmap in groups:
        for idx, (key, raw) in enumerate(rawmap.items()):
            counts, meta = sw.sweep_header(raw)
            row = {"group": gname, "key": key, "seconds": meta["seconds"],
                   "nonce": meta["nonce"]}
            for k, b in enumerate(sw.BITS):
                row[f"hits_{b}"] = int(counts[k])
            exact_rows.append(row)
            print(f"[exact] {gname} {idx+1}/{len(rawmap)} key={key} "
                  f"hits24={row['hits_24']} hits32={row['hits_32']} "
                  f"time={row['seconds']:.1f}s", flush=True)
            pd.DataFrame(exact_rows).to_csv(OUT / "HEADER_BIAS_EXACT.csv", index=False)

    ex = pd.DataFrame(exact_rows)
    ex.to_csv(OUT / "HEADER_BIAS_EXACT.csv", index=False)
    print("\nExact 24-bit summary by group:")
    print(ex.groupby("group")["hits_24"].agg(["count", "mean", "std", "min", "max"]).to_string())
    print("\n32-bit wins (>=2) by group:")
    print(ex.assign(win32=ex["hits_32"] >= 2).groupby("group")["win32"].agg(["count", "sum", "mean"]).to_string())
    # t-test weak vs strong
    w = ex[ex.group == "weak"]["hits_24"].to_numpy()
    s = ex[ex.group == "strong"]["hits_24"].to_numpy()
    if len(w) > 1 and len(s) > 1:
        t, p = ttest_ind(w, s, equal_var=False)
        print(f"\nWeak vs Strong 24-bit: mean_weak={w.mean():.2f} mean_strong={s.mean():.2f} "
              f"t={t:.3f} p={p:.4g}")
    r = ex[ex.group == "real"]["hits_24"].to_numpy()
    if len(w) > 1 and len(r) > 1:
        t, p = ttest_ind(w, r, equal_var=False)
        print(f"Weak vs Real 24-bit: mean_weak={w.mean():.2f} mean_real={r.mean():.2f} "
              f"t={t:.3f} p={p:.4g}")
    print("DONE")


if __name__ == "__main__":
    main()
