#!/usr/bin/env python3
"""Compare the original 2010 sample (67 templates) with the 500-template replication."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, binom

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"


def summarise(df: pd.DataFrame, label: str) -> dict:
    rows = []
    for b in (24, 28, 32):
        exp = 2.0 ** (32 - b)
        corr = df[f"hits_{b}"].to_numpy(dtype=np.int64) - 1
        obs = int(corr.sum()); expected = len(df) * exp
        z = (obs - expected) / np.sqrt(expected)
        rows.append({"group": label, "bits": b, "n": len(df), "observed": obs,
                     "expected": expected, "lift": obs / expected,
                     "z": float(z), "p": float(2 * norm.sf(abs(z))),
                     "max": int(corr.max()), "max_lift": float(corr.max() / exp)})
    return rows


def main() -> None:
    d1000 = pd.read_csv(OUT / "EXACT_SWEEP_1000.csv")
    d500 = pd.read_csv(OUT / "EXACT_SWEEP_2010_500.csv")
    orig = d1000[d1000.year == 2010].copy()
    comb = pd.concat([orig, d500], ignore_index=True)
    rows = summarise(orig, "orig_67") + summarise(d500, "repl_500") + summarise(comb, "combined_567")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "EXACT_SWEEP_2010_COMPARISON.csv", index=False)
    print(out.to_string(index=False))

    # outlier counts at 28 bits
    for label, g in [("orig_67", orig), ("repl_500", d500), ("combined", comb)]:
        c28 = g["hits_28"].to_numpy() - 1
        print(label, "c28>=25", int((c28 >= 25).sum()), ">=30", int((c28 >= 30).sum()),
              ">=35", int((c28 >= 35).sum()))

    # conditional p28|24 for the replication
    c24 = d500["hits_24"].to_numpy() - 1
    c28 = d500["hits_28"].to_numpy() - 1
    p28 = binom.sf(c28 - 1, c24, 1 / 16)
    top = d500.assign(c24=c24, c28=c28, p28=p28).sort_values("p28").head(10)
    print("\nreplication top conditional 28|24")
    print(top[["height", "c24", "c28", "p28"]].to_string(index=False))

    summary = {
        "orig_67": rows[:3],
        "repl_500": rows[3:6],
        "combined_567": rows[6:9],
        "orig_outliers_28": int(((orig["hits_28"] - 1) >= 25).sum()),
        "repl_outliers_28": int(((d500["hits_28"] - 1) >= 25).sum()),
        "candidate_53749_in_replication": bool((d500.height == 53749).any()),
    }
    (OUT / "EXACT_SWEEP_2010_COMPARISON.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("\nsaved", OUT / "EXACT_SWEEP_2010_COMPARISON.csv")


if __name__ == "__main__":
    main()
