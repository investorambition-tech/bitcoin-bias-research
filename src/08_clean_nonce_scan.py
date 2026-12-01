#!/usr/bin/env python3
"""Cleaned F1-F4 scan: weighted by BiasWeight on BiasCompleteSupport rows only.

Primary statistics are weighted; raw counts are kept for transparency.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
SPLIT = 586368


def build_candidates(n: np.ndarray) -> list[dict]:
    c = []
    for m in (2, 3, 4, 5, 7, 8, 10, 16, 32, 64, 100, 256, 1000):
        r = n % m
        for v in range(m):
            c.append({"family": "F1_mod", "candidate": f"mod{m}_{v}",
                      "mask": (r == v), "p0": 1.0 / m})
    for b in range(32):
        c.append({"family": "F2_bit", "candidate": f"bit{b}_1",
                  "mask": ((n >> b) & 1).astype(bool), "p0": 0.5})
    low = (n & 0xFF).astype(np.uint8); high = (n >> 24).astype(np.uint8)
    for v in range(256):
        c.append({"family": "F3_low8", "candidate": f"low8_{v}",
                  "mask": (low == v), "p0": 1 / 256})
        c.append({"family": "F3_high8", "candidate": f"high8_{v}",
                  "mask": (high == v), "p0": 1 / 256})
    ranges = {
        "lower_half": (n < 0x80000000, 0.5), "upper_half": (n >= 0x80000000, 0.5),
        "q1": (n < 0x40000000, 0.25), "q2": ((n >= 0x40000000) & (n < 0x80000000), 0.25),
        "q3": ((n >= 0x80000000) & (n < 0xC0000000), 0.25), "q4": (n >= 0xC0000000, 0.25),
        "small_16": (n < (1 << 16), 1 / 65536), "small_20": (n < (1 << 20), 1 / 1048576),
        "top_16": (n >= (0xFFFFFFFF - (1 << 16) + 1), 1 / 65536),
        "zero": (n == 0, 1 / 4294967296), "max": (n == 0xFFFFFFFF, 1 / 4294967296),
    }
    for name, (mask, p0) in ranges.items():
        c.append({"family": "F4_range", "candidate": name, "mask": mask, "p0": p0})
    return c


def wstats(mask: np.ndarray, w: np.ndarray, p0: float):
    sw = w.sum()
    p = float((w * mask).sum() / sw)
    ess = float(sw * sw / np.square(w).sum())
    se = np.sqrt(p0 * (1 - p0) / ess) if ess > 0 else np.inf
    z = (p - p0) / se if se > 0 else 0.0
    return p, ess, lift(p, p0), float(2 * norm.sf(abs(z)))


def lift(p: float, p0: float) -> float:
    return p / p0 if p0 > 0 else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="clean_frame.parquet")
    ap.add_argument("--weight", default="BiasWeight")
    ap.add_argument("--tag", default="CLEAN_NONCE_SCAN.csv")
    args = ap.parse_args()
    df = pd.read_parquet(OUT / args.frame).sort_values("height").reset_index(drop=True)
    n = df["nonce"].to_numpy(dtype=np.uint32)
    w = df[args.weight].to_numpy(dtype=np.float64)
    years = df["year"].to_numpy(dtype=np.int16)
    disc = (df["height"] < SPLIT).to_numpy()
    val = ~disc
    rows = []
    for c in build_candidates(n):
        mask = c["mask"]; p0 = c["p0"]
        p_w, ess, l_w, p_w_p = wstats(mask, w, p0)
        d_p, d_ess, d_l, d_pw = wstats(mask[disc], w[disc], p0)
        v_p, v_ess, v_l, v_pw = wstats(mask[val], w[val], p0)
        direction = 1 if d_l >= 1 else -1
        d_one = float(norm.sf((d_p - p0) / np.sqrt(p0 * (1 - p0) / d_ess))) if d_ess > 0 else 1.0
        v_one = (float(norm.sf((v_p - p0) / np.sqrt(p0 * (1 - p0) / v_ess)))
                 if direction > 0 else float(norm.cdf((v_p - p0) / np.sqrt(p0 * (1 - p0) / v_ess)))) if v_ess > 0 else 1.0
        ys, yp = [], []
        for y in np.unique(years):
            sel = years == y
            yp_w, y_ess, y_l, _ = wstats(mask[sel], w[sel], p0)
            ys.append(y_l)
            if y_ess > 0:
                z = (yp_w - p0) / np.sqrt(p0 * (1 - p0) / y_ess)
                yp.append(float(norm.sf(z)) if direction > 0 else float(norm.cdf(z)))
            else:
                yp.append(1.0)
        ys = np.array(ys); yp = np.array(yp)
        same = (ys >= 1) if direction > 0 else (ys <= 1)
        counts = [int(mask[years == y].sum()) for y in np.unique(years)]
        rows.append({
            "family": c["family"], "candidate": c["candidate"], "p0": p0,
            "weighted_frac": p_w, "weighted_lift": l_w, "ess": ess, "p_weighted": p_w_p,
            "discovery_frac": d_p, "discovery_lift": d_l, "discovery_ess": d_ess,
            "discovery_p": d_one,
            "validation_frac": v_p, "validation_lift": v_l, "validation_ess": v_ess,
            "validation_p": v_one,
            "replication_ok": ((v_l >= 1) if direction > 0 else (v_l <= 1)) and v_one < 0.05,
            "years_same_dir_sig": int((same & (yp < 0.05)).sum()),
            "years_with_ge4_blocks": int(sum(1 for x in counts if x >= 4)),
            "selected_fraction": p0,
            "direction": direction,
        })
    out = pd.DataFrame(rows)

    # Holm within family on the weighted discovery p
    out["p_holm"] = 1.0
    for fam, grp in out.groupby("family"):
        p = grp["discovery_p"].to_numpy(); order = np.argsort(p)
        adj = np.empty(len(p)); running = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (len(p) - rank) * p[idx]); running = max(running, val)
            adj[idx] = running
        out.loc[grp.index, "p_holm"] = adj

    out["passes"] = (
        (out["p_holm"] < 0.01)
        & (out["replication_ok"])
        & (out["years_same_dir_sig"] >= 4)
        & (out["years_with_ge4_blocks"] >= 4)
        & ((out["weighted_lift"] >= 1.20) | (out["weighted_lift"] <= 0.80))
        & (out["selected_fraction"] <= 0.20)
    )
    out.to_csv(OUT / args.tag, index=False)
    for fam, grp in out.groupby("family"):
        grp.sort_values(["passes", "discovery_p"], ascending=[False, True]).to_csv(
            OUT / f"{Path(args.tag).stem}_{fam}.csv", index=False
        )
    print(out.groupby("family").agg(n=("candidate", "size"), min_p=("discovery_p", "min"),
                                    passes=("passes", "sum")).to_string())
    print("\nTop 25")
    cols = ["family", "candidate", "selected_fraction", "weighted_lift", "discovery_lift",
            "discovery_p", "p_holm", "validation_lift", "validation_p",
            "replication_ok", "years_same_dir_sig", "passes"]
    print(out.sort_values("discovery_p").head(25)[cols].to_string(index=False))
    print("\npasses", int(out["passes"].sum()))
    if out["passes"].any():
        print(out.loc[out["passes"], cols].to_string(index=False))
    print("saved", OUT / args.tag)


if __name__ == "__main__":
    main()
