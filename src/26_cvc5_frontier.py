#!/usr/bin/env python3
"""Map the cvc5 SMT frontier: which (rounds, target bits) are solvable in 60 s."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
C5_PATH = STUDY / "src" / "25_backward_cvc5.py"

spec = importlib.util.spec_from_file_location("c5", C5_PATH)
c5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c5)

GRID = [(5, 20), (5, 24), (6, 8), (6, 12), (6, 16), (6, 20), (7, 8), (7, 12), (8, 8)]


def main() -> None:
    df = pd.read_parquet(OUT / "clean2_frame.parquet")
    h = int(df[df.year == 2017].height.iloc[0])
    header = c5.sw.header_at(h)
    rows = []
    for r, b in GRID:
        print("cvc5 r", r, "bits", b, flush=True)
        row = c5.solve(header, r, b)
        row["header_height"] = h
        rows.append(row)
        print(row, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "BACKWARD_CVC5_FRONTIER.csv", index=False)
    out = pd.DataFrame(rows)
    (OUT / "BACKWARD_CVC5_FRONTIER.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    print("saved", OUT / "BACKWARD_CVC5_FRONTIER.csv")


if __name__ == "__main__":
    main()
