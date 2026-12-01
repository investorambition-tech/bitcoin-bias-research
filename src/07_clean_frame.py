#!/usr/bin/env python3
"""Build the cleaned analysis frame from BIAS_CONTROL_V1.

Primary analysis uses only rows with BiasCompleteSupport=True (full 64-cell
core6 support).  BiasWeight is kept for weighted statistics.  2009 is dropped
because its strata are incomplete (57/64).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
BASE = ROOT / "data" / "processed" / "BIAS_CONTROL_V1"


def main() -> None:
    frame = pd.read_parquet(OUT / "study_frame.parquet")
    tr = pd.read_parquet(BASE / "TRAIN_BIAS_CONTROLLED.parquet",
                         columns=["height", "BiasCompleteSupport", "BiasSparseStratum"])
    va = pd.read_parquet(BASE / "VALIDATION_BIAS_CONTROLLED.parquet",
                         columns=["height", "BiasCompleteSupport", "BiasSparseStratum"])
    flags = pd.concat([tr, va], ignore_index=True)
    flags = flags.drop_duplicates("height")
    frame = frame.merge(flags, on="height", how="left", validate="one_to_one")
    frame["BiasCompleteSupport"] = frame["BiasCompleteSupport"].fillna(False).astype(bool)
    frame["BiasSparseStratum"] = frame["BiasSparseStratum"].fillna(False).astype(bool)

    clean = frame[frame["BiasCompleteSupport"]].copy()
    clean.to_parquet(OUT / "clean_frame.parquet", index=False)

    print("raw rows", len(frame), "clean rows", len(clean))
    print("years", int(clean.year.min()), int(clean.year.max()))
    print(clean.groupby("year").agg(n=("height", "size"),
                                    ess=("BiasWeight", lambda x: x.sum() ** 2 / (x ** 2).sum()),
                                    pools=("pool_clean", "nunique")).to_string())
    print("saved", OUT / "clean_frame.parquet")


if __name__ == "__main__":
    main()
