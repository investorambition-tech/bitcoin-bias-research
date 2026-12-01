#!/usr/bin/env python3
"""Analyze the 1,000-template x 2^32 sweep at 24 bits (and all thresholds)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
BITS = (8, 12, 16, 20, 24, 28, 32)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx]); run = max(run, val); adj[idx] = run
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="EXACT_SWEEP_1000.csv")
    args = ap.parse_args()
    d = pd.read_csv(OUT / args.input)
    n = len(d)
    print("templates", n, "years", int(d.year.min()), int(d.year.max()))

    rows = []
    for b in BITS:
        exp = 2.0 ** (32 - b)
        raw = d[f"hits_{b}"].to_numpy(dtype=np.int64)
        corr = raw - 1  # remove the known real nonce
        obs = int(corr.sum()); expected = n * exp
        z = (obs - expected) / np.sqrt(expected)
        p = float(2 * norm.sf(abs(z)))
        var = float(corr.var(ddof=1)) if n > 1 else 0.0
        phi = max(1.0, var / exp) if exp > 0 else 1.0
        zq = (obs - expected) / np.sqrt(expected * phi)
        pq = float(2 * norm.sf(abs(zq)))
        mx = int(corr.max())
        pmax = float(poisson.sf(mx - 1, exp)) if exp > 0 else 1.0
        rows.append({
            "bits": b, "templates": n, "expected_per_template": exp,
            "observed_total": obs, "expected_total": expected,
            "lift": obs / expected if expected else None,
            "z": float(z), "p": p, "variance_ratio": var / exp if exp else None,
            "z_quasi": float(zq), "p_quasi": pq,
            "max_corrected": mx, "max_lift": mx / exp if exp else None,
            "p_max": pmax,
        })
    out = pd.DataFrame(rows)
    out["p_max_holm"] = holm(out["p_max"].to_numpy())
    out.to_csv(OUT / "EXACT_SWEEP_1000_SUMMARY.csv", index=False)
    print(out.to_string(index=False))

    # per-year 24-bit
    yrows = []
    for y, g in d.groupby("year"):
        raw = g["hits_24"].to_numpy(dtype=np.int64) - 1
        exp = len(g) * 256.0
        obs = int(raw.sum())
        z = (obs - exp) / np.sqrt(exp)
        yrows.append({"year": int(y), "templates": len(g), "observed": obs,
                      "expected": exp, "lift": obs / exp,
                      "z": float(z), "p": float(2 * norm.sf(abs(z)))})
    ydf = pd.DataFrame(yrows)
    ydf.to_csv(OUT / "EXACT_SWEEP_1000_BY_YEAR.csv", index=False)
    print(ydf.to_string(index=False))

    summary = {
        "templates": n,
        "years": [int(d.year.min()), int(d.year.max())],
        "thresholds": out.to_dict(orient="records"),
        "by_year_24": ydf.to_dict(orient="records"),
        "power_24": {
            "expected_total": float(n * 256),
            "detectable_lift_total_5sigma": float(1 + 5 / np.sqrt(n * 256)),
            "detectable_lift_total_1pct": 1.01,
        },
    }
    (OUT / "EXACT_SWEEP_1000_SUMMARY.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("saved", OUT / "EXACT_SWEEP_1000_SUMMARY.csv")


if __name__ == "__main__":
    main()
