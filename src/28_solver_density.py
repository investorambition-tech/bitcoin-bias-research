#!/usr/bin/env python3
"""H-B: does cvc5 solve time at r=5 predict full-round template density?

50 templates from the 1,000 exact sweeps; density (hits_24/28/32) already known.
A fresh cvc5 solver per template, 20 s timeout, r=5, 16-bit target.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
C5_PATH = STUDY / "src" / "25_backward_cvc5.py"

spec = importlib.util.spec_from_file_location("c5", C5_PATH)
c5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c5)

TIMEOUT_MS = 20000
PER_YEAR = 3
SEED = 20261129


def main() -> None:
    d = pd.read_csv(OUT / "EXACT_SWEEP_1000.csv")
    rng = np.random.default_rng(SEED)
    picks = []
    for y, g in d.groupby("year"):
        k = min(PER_YEAR, len(g))
        picks.extend(rng.choice(g.height.to_numpy(), size=k, replace=False).tolist())
    picks = sorted(int(x) for x in picks)
    print("templates", len(picks), flush=True)

    rows = []
    for i, h in enumerate(picks):
        # fresh solver per template
        c5.solver = c5.cvc5.Solver(c5.tm)
        c5.solver.setLogic("QF_BV")
        c5.solver.setOption("produce-models", "true")
        c5.solver.setOption("tlimit-per", str(TIMEOUT_MS))
        raw = c5.sw.header_at(h)
        row = c5.solve(raw, 5, 16)
        src = d[d.height == h].iloc[0]
        row.update({"height": h, "year": int(src.year),
                    "hits_24": int(src.hits_24), "hits_28": int(src.hits_28),
                    "hits_32": int(src.hits_32)})
        rows.append(row)
        print(f"[{i+1}/{len(picks)}] h={h} y={row['year']} status={row['status']} "
              f"t={row['seconds']:.1f}s hits24={row['hits_24']}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "SOLVER_DENSITY.csv", index=False)

    out = pd.DataFrame(rows)
    sat = out[out.status == "sat"].copy()
    summary = {"templates": len(out), "sat": len(sat), "timeout": int((out.status != "sat").sum()),
               "timeout_ms": TIMEOUT_MS, "rounds": 5, "bits": 16}
    for col in ("hits_24", "hits_28", "hits_32"):
        if len(sat) > 5:
            rho, p = spearmanr(sat.seconds, sat[col])
            summary[f"spearman_time_{col}"] = {"rho": float(rho), "p": float(p), "n": len(sat)}
        if (out.status == "sat").any() and (out.status != "sat").any():
            u = mannwhitneyu(sat[col], out.loc[out.status != "sat", col], alternative="two-sided")
            summary[f"mwu_sat_vs_timeout_{col}"] = {"p": float(u.pvalue),
                                                    "median_sat": float(sat[col].median()),
                                                    "median_timeout": float(out.loc[out.status != "sat", col].median())}
    (OUT / "SOLVER_DENSITY_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("saved", OUT / "SOLVER_DENSITY.csv")


if __name__ == "__main__":
    main()
