#!/usr/bin/env python3
"""cvc5 16-bit frontier on one fixed header (default 733623, used by H-A).

A fresh solver is created for every round so learnt clauses from a timeout do
not leak into the next measurement.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=733623)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--rounds", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--timeout-ms", type=int, default=60000)
    ap.add_argument("--tag", default="BACKWARD_CVC5_H733623")
    args = ap.parse_args()

    header = c5.sw.header_at(args.height)
    rows = []
    for r in args.rounds:
        c5.solver = c5.cvc5.Solver(c5.tm)
        c5.solver.setLogic("QF_BV")
        c5.solver.setOption("produce-models", "true")
        c5.solver.setOption("tlimit-per", str(args.timeout_ms))
        row = c5.solve(header, r, args.bits)
        row["header_height"] = args.height
        rows.append(row)
        print(r, row, flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"{args.tag}.csv", index=False)
        (OUT / f"{args.tag}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(pd.DataFrame(rows).to_string(index=False))
    print("saved", OUT / f"{args.tag}.csv")


if __name__ == "__main__":
    main()
