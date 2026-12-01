#!/usr/bin/env python3
"""Network/strategy audit: pool streaks, intervals, version rolling.

No live network or orphan data; this is a historical main-chain analysis.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kstest, norm

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"


def main() -> None:
    df = pd.read_parquet(OUT / "clean2_frame.parquet",
                         columns=["height", "year", "timestamp", "nonce", "version",
                                  "pool_clean", "pool_known", "interval"])
    df = df.sort_values("height").reset_index(drop=True)
    df["version_rolling"] = (df.version.to_numpy(dtype=np.uint32) & 0x1FFFE000) != 0

    # 1) same-pool consecutive pairs vs year-specific shares
    rows = []
    for y, g in df.groupby("year"):
        g = g.sort_values("height")
        known = g[g.pool_known]
        n = len(known)
        if n < 100:
            continue
        counts = known.pool_clean.value_counts()
        p = counts / n
        exp = float((p * p).sum() * (n - 1))
        obs = int((known.pool_clean.to_numpy()[1:] == known.pool_clean.to_numpy()[:-1]).sum())
        sd = np.sqrt(max(exp * (1 - exp / max(1, n - 1)), 1e-9))
        z = (obs - exp) / sd
        rows.append({"year": int(y), "n": n, "observed_same": obs,
                     "expected_same": exp, "z": float(z),
                     "p": float(2 * norm.sf(abs(z)))})
    streaks = pd.DataFrame(rows)

    # 2) pool-specific same-pool transition rate
    pool_rows = []
    for pool, g in df[df.pool_known].groupby("pool_clean"):
        g = g.sort_values("height")
        if len(g) < 1000:
            continue
        nxt = g.pool_clean.to_numpy()[1:] == g.pool_clean.to_numpy()[:-1]
        obs = int(nxt.sum()); n = len(nxt)
        # baseline: pool's share in its active years
        p = float(g.groupby("year").size().div(df[df.year.isin(g.year.unique())].groupby("year").size()).mean())
        p = min(max(p, 1e-6), 1 - 1e-6)
        pv = float(binomtest(obs, n, p, alternative="two-sided").pvalue)
        pool_rows.append({"pool": pool, "n_transitions": n, "same_next": obs,
                          "baseline_share": p, "lift": (obs / n) / p if p else None,
                          "p": pv})

    # 3) interval after pool block vs global
    iv_rows = []
    global_iv = df.loc[df.interval > 0, "interval"].to_numpy(dtype=float)
    for pool, g in df[df.pool_known].groupby("pool_clean"):
        if len(g) < 1000:
            continue
        iv = g.loc[g.interval > 0, "interval"].to_numpy(dtype=float)
        if len(iv) < 100:
            continue
        ks = kstest(iv, global_iv)
        iv_rows.append({"pool": pool, "n": len(iv), "mean": float(iv.mean()),
                        "median": float(np.median(iv)), "ks": float(ks.statistic),
                        "p": float(ks.pvalue)})

    # 4) version rolling by pool/year
    vr = df[df.pool_known].groupby(["year", "pool_clean"]).agg(
        n=("version", "size"), rolling=("version_rolling", "mean")).reset_index()
    vr = vr[vr.n >= 200]

    streaks.to_csv(OUT / "NETWORK_POOL_STREAKS.csv", index=False)
    pd.DataFrame(pool_rows).to_csv(OUT / "NETWORK_POOL_TRANSITIONS.csv", index=False)
    pd.DataFrame(iv_rows).to_csv(OUT / "NETWORK_POOL_INTERVALS.csv", index=False)
    vr.to_csv(OUT / "NETWORK_VERSION_ROLLING.csv", index=False)

    summary = {
        "years": [int(df.year.min()), int(df.year.max())],
        "same_pool_pairs": {
            "observed": int(streaks.observed_same.sum()),
            "expected": float(streaks.expected_same.sum()),
            "min_p": float(streaks.p.min()) if len(streaks) else None,
        },
        "pool_transition_min_p": float(min((r["p"] for r in pool_rows), default=1.0)),
        "pool_interval_min_p": float(min((r["p"] for r in iv_rows), default=1.0)),
        "version_rolling_2023": float(df[(df.year == 2023) & df.pool_known].version_rolling.mean()),
        "limitations": [
            "Main-chain only; no orphan/uncle data.",
            "No pool hashrate; shares are block-count proxies.",
            "No live stratum/network latency.",
        ],
    }
    (OUT / "NETWORK_STRATEGY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(streaks.to_string(index=False))
    print("saved", OUT / "NETWORK_STRATEGY.json")


if __name__ == "__main__":
    main()
