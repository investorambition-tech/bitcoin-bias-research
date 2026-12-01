#!/usr/bin/env python3
"""Clean cvc5 frontier, one protocol, fresh solver per point.

Every (rounds, bits) point is measured on a fixed header with a 60 s per-query
limit. Results are checkpointed to CSV/JSON after each point. This replaces the
mixed ad-hoc runs whose intermediate points were not all saved.
"""
from __future__ import annotations

import argparse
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

GRID = [
    (16, 8), (20, 8), (22, 8), (24, 8),
    (8, 12), (10, 12), (11, 12), (12, 12),
    (4, 16), (5, 16), (6, 16),
    (4, 20), (5, 20),
    (4, 24),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=446033)
    ap.add_argument("--timeout-ms", type=int, default=60000)
    ap.add_argument("--tag", default="BACKWARD_CVC5_FRONTIER_V2")
    args = ap.parse_args()

    header = c5.sw.header_at(args.height)
    rows = []
    for r, b in GRID:
        c5.solver = c5.cvc5.Solver(c5.tm)
        c5.solver.setLogic("QF_BV")
        c5.solver.setOption("produce-models", "true")
        c5.solver.setOption("tlimit-per", str(args.timeout_ms))
        row = c5.solve(header, r, b)
        row["header_height"] = args.height
        rows.append(row)
        print(f"r={r} bits={b} -> {row['status']} {row['seconds']:.2f}s "
              f"verified={row.get('verified')}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"{args.tag}.csv", index=False)
        (OUT / f"{args.tag}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print("saved", OUT / f"{args.tag}.csv")


if __name__ == "__main__":
    main()
