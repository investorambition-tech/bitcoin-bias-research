#!/usr/bin/env python3
"""Correct the exact sweep for the known real block nonce.

Every 2^32 sweep includes the block's actual nonce, which is itself a winner
at every tested threshold (the network target is ~80 bits, so the top 32 bits
of the LE integer are 0).  Subtract one from each count before comparing
with 2^(32-b).

NOTE: the threshold is on s[7] (mining-relevant prefix), NOT s[0]. An earlier
draft of this script used s[0] (wrong word); the published results were
produced with s[7]. See CORRECTIONS.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
BITS = (8, 12, 16, 20, 24, 28, 32)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="EXACT_SWEEP.csv")
    ap.add_argument("--output", default="EXACT_SWEEP_CORRECTED.csv")
    args = ap.parse_args()
    d = pd.read_csv(OUT / args.input)
    rows = []
    for b in BITS:
        exp = 2.0 ** (32 - b)
        obs = d[f"hits_{b}"].to_numpy(dtype=np.int64)
        corr = obs - 1  # remove the known real nonce (guaranteed hit: its H0=0)
        p = np.array([float(poisson.sf(int(x) - 1, exp)) if x > 0 else 1.0 for x in corr])
        adj = holm(p)
        for i, h in enumerate(d["height"].to_numpy()):
            rows.append({
                "height": int(h), "year": int(d["year"].iloc[i]),
                "pool": d["pool"].iloc[i], "bits": b,
                "hits_raw": int(obs[i]), "hits_corrected": int(corr[i]),
                "expected": exp, "lift": float(corr[i] / exp),
                "p": float(p[i]), "p_holm": float(adj[i]),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / args.output, index=False)
    summ = out.groupby("bits").agg(
        headers=("height", "size"),
        total_corrected=("hits_corrected", "sum"),
        total_expected=("expected", "sum"),
        max_corrected=("hits_corrected", "max"),
        max_lift=("lift", "max"),
        min_p=("p", "min"),
        min_p_holm=("p_holm", "min"),
    )
    summ["z_total"] = ((summ.total_corrected - summ.total_expected)
                       / np.sqrt(summ.total_expected))
    print(summ.to_string())
    print("saved", OUT / args.output)


if __name__ == "__main__":
    main()
