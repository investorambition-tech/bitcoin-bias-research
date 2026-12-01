#!/usr/bin/env python3
"""Bounded causal-cleaning (debiasing) experiment on observed wins.

We cannot remove scan policy from a single winning nonce without exact enumeration,
but we can weight observed wins by inverse pool-year frequency to reduce
pool-dominance confounding, then test whether behavioral fingerprints change.

This is a sensitivity/cleaning check, not a claim of causal identification.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
FRAME = OUT / "clean2_frame.parquet"


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * x) / np.sum(w))


def main() -> None:
    df = pd.read_parquet(FRAME)
    df = df.copy()
    df["bit7"] = ((df["nonce"].to_numpy() >> 7) & 1).astype(int)
    df["low8_zero"] = (df["nonce"].to_numpy() & 0xFF == 0).astype(int)
    df["low8_lt8"] = (df["nonce"].to_numpy() & 0xFF < 8).astype(int)
    df["version_rolling"] = (df["version"].to_numpy() & 0x1FFFE000 != 0).astype(int)

    # IPW by pool-year frequency (reduce pool-dominance confounding)
    counts = df.groupby(["pool_clean", "year"]).size()
    df["ipw"] = df.apply(lambda r: 1.0 / counts.loc[(r["pool_clean"], r["year"])], axis=1)
    df["ipw"] = df["ipw"] / df["ipw"].mean()

    # Truncated IPW (reduce variance)
    q99 = df["ipw"].quantile(0.99)
    df["ipw_trunc"] = df["ipw"].clip(upper=q99)
    df["ipw_trunc"] = df["ipw_trunc"] / df["ipw_trunc"].mean()

    rows = []
    for year in sorted(df["year"].unique()):
        g = df[df["year"] == year]
        for wname in ["unweighted", "ipw", "ipw_trunc"]:
            w = np.ones(len(g)) if wname == "unweighted" else g[wname].to_numpy()
            rows.append({
                "year": int(year),
                "weight": wname,
                "n": int(len(g)),
                "bit7": weighted_mean(g["bit7"].to_numpy(), w),
                "low8_zero": weighted_mean(g["low8_zero"].to_numpy(), w),
                "low8_lt8": weighted_mean(g["low8_lt8"].to_numpy(), w),
                "version_rolling": weighted_mean(g["version_rolling"].to_numpy(), w),
            })

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "CAUSAL_CLEANING_COMPARE.csv", index=False)

    # Overall comparison
    overall = []
    for wname in ["unweighted", "ipw", "ipw_trunc"]:
        w = np.ones(len(df)) if wname == "unweighted" else df[wname].to_numpy()
        overall.append({
            "weight": wname,
            "n": int(len(df)),
            "bit7": weighted_mean(df["bit7"].to_numpy(), w),
            "low8_zero": weighted_mean(df["low8_zero"].to_numpy(), w),
            "low8_lt8": weighted_mean(df["low8_lt8"].to_numpy(), w),
            "version_rolling": weighted_mean(df["version_rolling"].to_numpy(), w),
            "ipw_mean": float(df[wname].mean()) if wname != "unweighted" else 1.0,
            "ipw_max": float(df[wname].max()) if wname != "unweighted" else 1.0,
        })
    overall_df = pd.DataFrame(overall)
    overall_df.to_csv(OUT / "CAUSAL_CLEANING_OVERALL.csv", index=False)

    summary = {
        "method": "IPW by pool-year frequency (+ truncated)",
        "note": "Sensitivity check only; exact enumeration remains gold standard.",
        "overall": overall_df.to_dict(orient="records"),
        "by_year": out.to_dict(orient="records"),
    }
    (OUT / "CAUSAL_CLEANING.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("saved causal cleaning files")
    print(overall_df.to_string(index=False))
    print("\nLast 5 years (unweighted vs ipw_trunc):")
    print(out[out.weight.isin(["unweighted", "ipw_trunc"])].tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
