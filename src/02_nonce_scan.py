#!/usr/bin/env python3
"""F1-F4: nonce residue/bit/byte/range scans with time-split replication."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
OUT.mkdir(parents=True, exist_ok=True)
SPLIT_HEIGHT = 586368


def one_sided_p(obs: int, n: int, p0: float, direction: int) -> float:
    if n == 0:
        return 1.0
    if direction >= 0:
        return float(binomtest(int(obs), int(n), p0, alternative="greater").pvalue)
    return float(binomtest(int(obs), int(n), p0, alternative="less").pvalue)


def two_sided_p(obs: int, n: int, p0: float) -> float:
    if n == 0:
        return 1.0
    return float(binomtest(int(obs), int(n), p0, alternative="two-sided").pvalue)


def weighted_stats(mask: np.ndarray, w: np.ndarray, p0: float) -> tuple[float, float, float]:
    """Return weighted proportion, effective n, and two-sided normal p."""
    wsum = w.sum()
    if wsum <= 0:
        return np.nan, 0.0, 1.0
    p = float((w * mask).sum() / wsum)
    ess = float(wsum * wsum / np.square(w).sum())
    if ess <= 0 or p0 <= 0 or p0 >= 1:
        return p, ess, 1.0
    se = np.sqrt(p0 * (1 - p0) / ess)
    z = (p - p0) / se if se > 0 else 0.0
    return p, ess, float(2 * norm.sf(abs(z)))


def build_candidates(df: pd.DataFrame) -> list[dict]:
    n = df["nonce"].to_numpy(dtype=np.uint32)
    cands: list[dict] = []

    for m in (2, 3, 4, 5, 7, 8, 10, 16, 32, 64, 100, 256, 1000):
        r = n % m
        for v in range(m):
            cands.append({
                "family": "F1_mod", "candidate": f"mod{m}_{v}",
                "mask": (r == v), "p0": 1.0 / m, "m": m,
            })

    for b in range(32):
        cands.append({
            "family": "F2_bit", "candidate": f"bit{b}_1",
            "mask": ((n >> b) & 1).astype(bool), "p0": 0.5, "m": 2,
        })

    low = (n & 0xFF).astype(np.uint8)
    high = (n >> 24).astype(np.uint8)
    for v in range(256):
        cands.append({"family": "F3_low8", "candidate": f"low8_{v}",
                      "mask": (low == v), "p0": 1 / 256, "m": 256})
        cands.append({"family": "F3_high8", "candidate": f"high8_{v}",
                      "mask": (high == v), "p0": 1 / 256, "m": 256})

    ranges = {
        "lower_half": (n < 0x80000000, 0.5),
        "upper_half": (n >= 0x80000000, 0.5),
        "q1": (n < 0x40000000, 0.25),
        "q2": ((n >= 0x40000000) & (n < 0x80000000), 0.25),
        "q3": ((n >= 0x80000000) & (n < 0xC0000000), 0.25),
        "q4": (n >= 0xC0000000, 0.25),
        "small_16": (n < (1 << 16), 1 / 65536),
        "small_20": (n < (1 << 20), 1 / 1048576),
        "top_16": (n >= (0xFFFFFFFF - (1 << 16) + 1), 1 / 65536),
        "zero": (n == 0, 1 / 4294967296),
        "max": (n == 0xFFFFFFFF, 1 / 4294967296),
    }
    for name, (mask, p0) in ranges.items():
        cands.append({"family": "F4_range", "candidate": name, "mask": mask,
                      "p0": p0, "m": int(round(1 / p0)) if p0 > 0 else 0})
    return cands


def main() -> None:
    df = pd.read_parquet(OUT / "study_frame.parquet")
    df = df.sort_values("height").reset_index(drop=True)
    n = df["nonce"].to_numpy(dtype=np.uint32)
    w = df["BiasWeight"].to_numpy(dtype=np.float64)
    years = df["year"].to_numpy(dtype=np.int16)
    is_disc = (df["height"] < SPLIT_HEIGHT).to_numpy()
    is_val = ~is_disc

    cands = build_candidates(df)
    rows = []
    for c in cands:
        mask = c["mask"]
        p0 = c["p0"]
        obs = int(mask.sum())
        ntot = len(mask)
        exp = ntot * p0
        lift_raw = obs / exp if exp > 0 else np.nan
        p_raw = two_sided_p(obs, ntot, p0)
        p_w, ess_w, p_weighted = weighted_stats(mask.astype(float), w, p0)

        d_obs = int(mask[is_disc].sum()); d_n = int(is_disc.sum())
        v_obs = int(mask[is_val].sum()); v_n = int(is_val.sum())
        d_exp = d_n * p0; v_exp = v_n * p0
        d_lift = d_obs / d_exp if d_exp > 0 else np.nan
        v_lift = v_obs / v_exp if v_exp > 0 else np.nan
        d_p = two_sided_p(d_obs, d_n, p0)
        direction = 1 if d_lift >= 1 else -1
        v_p = one_sided_p(v_obs, v_n, p0, direction)
        replication = (v_lift >= 1 if direction > 0 else v_lift <= 1) and v_p < 0.05

        year_lifts = []
        year_ps = []
        for y in np.unique(years):
            sel = years == y
            yo = int(mask[sel].sum()); yn = int(sel.sum())
            ye = yn * p0
            yl = yo / ye if ye > 0 else np.nan
            yp = one_sided_p(yo, yn, p0, direction) if yn > 0 else 1.0
            year_lifts.append(yl); year_ps.append(yp)
        year_lifts = np.array(year_lifts, dtype=float)
        year_ps = np.array(year_ps, dtype=float)
        same_dir = (year_lifts >= 1) if direction > 0 else (year_lifts <= 1)
        n_sig_years = int((same_dir & (year_ps < 0.05)).sum())
        yearly_counts = [int(mask[years == y].sum()) for y in np.unique(years)]
        n_years_ge4 = int(sum(1 for x in yearly_counts if x >= 4))

        rows.append({
            "family": c["family"], "candidate": c["candidate"], "m": c["m"],
            "n_total": ntot, "observed": obs, "expected": exp,
            "selected_fraction": exp / ntot,
            "lift_raw": lift_raw, "p_raw": p_raw,
            "weighted_p": p_w, "ess_weighted": ess_w, "p_weighted": p_weighted,
            "discovery_observed": d_obs, "discovery_expected": d_exp,
            "discovery_lift": d_lift, "discovery_p": d_p,
            "validation_observed": v_obs, "validation_expected": v_exp,
            "validation_lift": v_lift, "validation_p": v_p,
            "replication_ok": replication,
            "direction": direction,
            "years_same_dir_sig": n_sig_years,
            "years_with_ge4_blocks": n_years_ge4,
            "n_years": len(np.unique(years)),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "NONCE_SCAN_ALL.csv", index=False)

    # Holm within each family
    out["p_holm"] = 1.0
    for fam, grp in out.groupby("family"):
        p = grp["discovery_p"].to_numpy()
        order = np.argsort(p)
        m = len(p)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (m - rank) * p[idx])
            running = max(running, val)
            adj[idx] = running
        out.loc[grp.index, "p_holm"] = adj

    out["passes"] = (
        (out["p_holm"] < 0.01)
        & (out["replication_ok"])
        & (out["years_same_dir_sig"] >= 4)
        & (out["years_with_ge4_blocks"] >= 4)
        & ((out["lift_raw"] >= 1.20) | (out["lift_raw"] <= 0.80))
        & (out["selected_fraction"] <= 0.20)
    )

    for fam, grp in out.groupby("family"):
        grp.sort_values(["passes", "discovery_p"], ascending=[False, True]).to_csv(
            OUT / f"{fam}.csv", index=False
        )

    print("families")
    print(out.groupby("family").agg(n=("candidate", "size"), min_p=("discovery_p", "min"),
                                    passes=("passes", "sum")).to_string())
    print("\nTop 25 by discovery p:")
    cols = ["family", "candidate", "selected_fraction", "lift_raw", "discovery_lift",
            "discovery_p", "p_holm", "validation_lift", "validation_p",
            "replication_ok", "years_same_dir_sig", "passes"]
    print(out.sort_values("discovery_p").head(25)[cols].to_string(index=False))
    print("\nAny passes:", int(out["passes"].sum()))
    if out["passes"].any():
        print(out.loc[out["passes"], cols].to_string(index=False))
    print("saved", OUT / "NONCE_SCAN_ALL.csv")


if __name__ == "__main__":
    main()
