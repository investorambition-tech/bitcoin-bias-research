#!/usr/bin/env python3
"""Build the twice-cleaned frame from DATA_DEBIAS_V2_STAGE_BF.

selected_descriptive_weight is cross-fitted, capped at 8, and balances core6
within pool x year x version x difficulty.  This is the strongest cleaning in
the project; it is descriptive, not causal.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
BASE = ROOT / "results" / "DATA_DEBIAS_V2_STAGE_BF"


def main() -> None:
    frame = pd.read_parquet(OUT / "study_frame.parquet")
    cols = ["height", "selected_descriptive_weight", "pool_group", "attribution_status",
            "version_group", "difficulty_band", "week", "fold"]
    tr = pd.read_parquet(BASE / "DISCOVERY_AUDITED.parquet", columns=cols)
    va = pd.read_parquet(BASE / "VALIDATION_AUDITED.parquet", columns=cols)
    aud = pd.concat([tr, va], ignore_index=True).drop_duplicates("height")
    frame = frame.merge(aud, on="height", how="left", validate="one_to_one")
    frame = frame.rename(columns={"selected_descriptive_weight": "CleanWeight"})
    if frame["CleanWeight"].isna().any():
        raise ValueError("missing CleanWeight rows")
    frame["CleanWeight"] = frame["CleanWeight"].astype(float)
    frame.to_parquet(OUT / "clean2_frame.parquet", index=False)

    w = frame["CleanWeight"].to_numpy()
    print("rows", len(frame), "years", int(frame.year.min()), int(frame.year.max()))
    print("weight", frame["CleanWeight"].describe().to_dict())
    print("ess", float(w.sum() ** 2 / (w ** 2).sum()))
    print(frame.groupby("year").agg(
        n=("height", "size"),
        ess=("CleanWeight", lambda x: x.sum() ** 2 / (x ** 2).sum()),
        maxw=("CleanWeight", "max")).to_string())
    print("saved", OUT / "clean2_frame.parquet")


if __name__ == "__main__":
    main()
