#!/usr/bin/env python3
"""Cleaned pool fingerprints on BiasCompleteSupport rows, weighted by BiasWeight."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"


def wfrac(mask: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    sw = w.sum()
    p = float((w * mask).sum() / sw)
    ess = float(sw * sw / np.square(w).sum())
    return p, ess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="clean_frame.parquet")
    ap.add_argument("--weight", default="BiasWeight")
    ap.add_argument("--tag", default="CLEAN")
    args = ap.parse_args()
    df = pd.read_parquet(OUT / args.frame)
    df = df[df["pool_known"]].copy()
    n = df["nonce"].to_numpy(dtype=np.uint32)
    w = df[args.weight].to_numpy(dtype=np.float64)
    df["low8_lt8"] = ((n & 0xFF) < 8)
    df["low8_lt64"] = ((n & 0xFF) < 64)
    df["lt2p20"] = n < (1 << 20)
    df["lower_half"] = n < 0x80000000

    # global weighted per year
    global_rows = []
    for y, g in df.groupby("year"):
        for col in ("low8_lt8", "low8_lt64", "lt2p20", "lower_half"):
            p, ess = wfrac(g[col].to_numpy(), g[args.weight].to_numpy())
            global_rows.append({"year": y, "feature": col, "global_p": p, "global_ess": ess})
    glob = pd.DataFrame(global_rows)

    rows = []
    for (pool, year), g in df.groupby(["pool_clean", "year"]):
        if len(g) < 200:
            continue
        for col in ("low8_lt8", "low8_lt64", "lt2p20", "lower_half"):
            p, ess = wfrac(g[col].to_numpy(), g[args.weight].to_numpy())
            gp = float(glob.loc[(glob.year == year) & (glob.feature == col), "global_p"].iloc[0])
            lift = p / gp if gp > 0 else np.nan
            se = np.sqrt(gp * (1 - gp) / ess) if ess > 0 else np.inf
            z = (p - gp) / se if se > 0 else 0.0
            rows.append({"pool": pool, "year": int(year), "n": len(g), "feature": col,
                         "weighted_p": p, "global_p": gp, "lift": lift, "ess": ess,
                         "p": float(norm.sf(z))})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{args.tag}_POOL_FINGERPRINTS.csv", index=False)

    summ = []
    for (pool, feat), g in out.groupby(["pool", "feature"]):
        if g.n.sum() < 2000 or len(g) < 3:
            continue
        summ.append({"pool": pool, "feature": feat, "years": len(g), "blocks": int(g.n.sum()),
                     "sig_years": int((g.p < 0.05).sum()),
                     "median_lift": float(g.lift.median()),
                     "max_lift": float(g.lift.max())})
    summ = pd.DataFrame(summ).sort_values(["feature", "sig_years", "median_lift"],
                                          ascending=[True, False, False])
    summ.to_csv(OUT / f"{args.tag}_POOL_SUMMARY.csv", index=False)
    for feat in ("low8_lt8", "lt2p20"):
        print(feat)
        print(summ[summ.feature == feat].head(15).to_string(index=False))
        print()
    print("saved", OUT / f"{args.tag}_POOL_FINGERPRINTS.csv")


if __name__ == "__main__":
    main()
