#!/usr/bin/env python3
"""Implementation/RNG audit on 2009-2023 headers.

We cannot measure ASIC power/timing without hardware.  We can test the data
for weak-RNG signatures: nonce duplicates, reuse within pool/year, sequential
runs, zero/max nonces, timestamp anomalies.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"


def main() -> None:
    df = pd.read_parquet(OUT / "clean2_frame.parquet",
                         columns=["height", "year", "nonce", "timestamp", "version",
                                  "pool_clean", "pool_known"])
    df = df.sort_values("height").reset_index(drop=True)
    n = len(df)
    nonce = df.nonce.to_numpy(dtype=np.uint32)

    vc = pd.Series(nonce).value_counts()
    dup_groups = int((vc > 1).sum())
    dup_extra = int((vc[vc > 1] - 1).sum())
    expected_collisions = n * (n - 1) / (2 * 2**32)

    # duplicates within pool and year
    dup_pool = 0
    dup_year = 0
    for _, g in df.groupby(["pool_clean", "year"]):
        v = g.nonce.value_counts()
        dup_pool += int((v > 1).sum())
    for _, g in df.groupby("year"):
        v = g.nonce.value_counts()
        dup_year += int((v > 1).sum())

    # consecutive deltas
    delta = np.diff(nonce.astype(np.int64))
    same_pool = (df.pool_known.to_numpy()[-1] & df.pool_known.to_numpy()[1:] &
                 (df.pool_clean.to_numpy()[-1] == df.pool_clean.to_numpy()[1:]))
    delta_same = delta[same_pool]
    def frac(x, vals):
        return float(np.isin(x, vals).mean()) if len(x) else None
    seq = {
        "n_pairs": int(len(delta)),
        "delta_plus1": frac(delta, [1]),
        "delta_minus1": frac(delta, [-1]),
        "delta_abs_le_16": float((np.abs(delta) <= 16).mean()),
        "delta_zero": frac(delta, [0]),
        "same_pool_pairs": int(len(delta_same)),
        "same_pool_plus1": frac(delta_same, [1]),
        "same_pool_abs_le_16": float((np.abs(delta_same) <= 16).mean()) if len(delta_same) else None,
    }

    # timestamp anomalies
    ts = df.timestamp.to_numpy(dtype=np.int64)
    ts_delta = np.diff(ts)
    ts_anom = {
        "backwards": int((ts_delta < 0).sum()),
        "duplicates": int((ts_delta == 0).sum()),
        "lt_10s": int((ts_delta < 10).sum()),
        "gt_3600s": int((ts_delta > 3600).sum()),
        "max_forward": int(ts_delta.max()),
        "min_backward": int(ts_delta.min()),
    }

    zero = int((nonce == 0).sum())
    maxn = int((nonce == 0xFFFFFFFF).sum())
    small16 = int((nonce < (1 << 16)).sum())
    small20 = int((nonce < (1 << 20)).sum())

    result = {
        "rows": n,
        "years": [int(df.year.min()), int(df.year.max())],
        "nonce_duplicate_groups": dup_groups,
        "nonce_duplicate_extra_blocks": dup_extra,
        "nonce_expected_collisions_uniform": float(expected_collisions),
        "nonce_duplicate_groups_same_pool_year": dup_pool,
        "nonce_duplicate_groups_same_year": dup_year,
        "nonce_zero": zero,
        "nonce_max": maxn,
        "nonce_lt_2p16": small16,
        "nonce_lt_2p20": small20,
        "sequential": seq,
        "timestamp": ts_anom,
        "side_channel": "not executable without ASIC/lab power or timing traces",
    }
    (OUT / "IMPLEMENTATION_RNG.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("saved", OUT / "IMPLEMENTATION_RNG.json")


if __name__ == "__main__":
    main()
