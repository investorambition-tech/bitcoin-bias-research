#!/usr/bin/env python3
"""Close two cheap gaps vs bmrl: hash/target uniformity and miner fingerprints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kstest

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
FRAME = OUT / "clean2_frame.parquet"


def main() -> None:
    df = pd.read_parquet(FRAME, columns=["height", "year", "hash", "nonce", "version"])
    heads = pd.read_parquet(ROOT / "data" / "verified" / "headers_verified.parquet",
                            columns=["height", "target"])
    df = df.merge(heads, on="height", how="left", validate="one_to_one")
    print("rows", len(df), "years", int(df.year.min()), int(df.year.max()),
          "target_missing", int(df.target.isna().sum()))

    # 1) hash/target uniformity: conditional on success, u should be U(0,1)
    hashes = df["hash"].astype(str).to_numpy()
    targets = df["target"].astype(str).to_numpy()
    u = np.empty(len(df), dtype=np.float64)
    for i, (h, t) in enumerate(zip(hashes, targets)):
        hi = int(h, 16) if not h.startswith("0x") else int(h, 16)
        ti = int(t, 16) if not t.startswith("0x") else int(t, 16)
        u[i] = hi / ti if ti else np.nan
    ok = np.isfinite(u) & (u >= 0) & (u <= 1)
    uu = u[ok]
    ks = kstest(uu, "uniform")
    print("uniform n", len(uu), "mean", float(uu.mean()), "median", float(np.median(uu)),
          "KS", float(ks.statistic), "p", float(ks.pvalue))

    # per-year KS
    rows = []
    years = df["year"].to_numpy()
    for y in np.unique(years):
        sel = (years == y) & ok
        if sel.sum() < 100:
            continue
        k = kstest(u[sel], "uniform")
        rows.append({"year": int(y), "n": int(sel.sum()), "mean_u": float(u[sel].mean()),
                     "ks": float(k.statistic), "p": float(k.pvalue)})
    pd.DataFrame(rows).to_csv(OUT / "GAP_HASH_TARGET_KS.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # 2) version rolling and nonce bit 7
    version = df["version"].to_numpy(dtype=np.uint32)
    nonce = df["nonce"].to_numpy(dtype=np.uint32)
    df["version_low16"] = version & 0xFFFF
    df["version_rolling"] = df["version_low16"] != 0
    df["nonce_bit7"] = ((nonce >> 7) & 1).astype(bool)
    df["nonce_bit6"] = ((nonce >> 6) & 1).astype(bool)

    fp = []
    for y, g in df.groupby("year"):
        n = len(g)
        vr = int(g["version_rolling"].sum())
        b7 = int(g["nonce_bit7"].sum())
        b6 = int(g["nonce_bit6"].sum())
        fp.append({
            "year": int(y), "n": n,
            "version_rolling_frac": vr / n,
            "nonce_bit7_frac": b7 / n, "nonce_bit7_p": float(binomtest(b7, n, 0.5).pvalue),
            "nonce_bit6_frac": b6 / n, "nonce_bit6_p": float(binomtest(b6, n, 0.5).pvalue),
            "distinct_low16": int(g["version_low16"].nunique()),
        })
    fp = pd.DataFrame(fp)
    fp.to_csv(OUT / "GAP_MINER_FINGERPRINTS.csv", index=False)
    print(fp.to_string(index=False))

    summary = {
        "hash_target": {"n": int(len(uu)), "mean": float(uu.mean()),
                        "median": float(np.median(uu)), "ks": float(ks.statistic),
                        "p": float(ks.pvalue)},
        "version_rolling_frac": float(df["version_rolling"].mean()),
        "nonce_bit7_frac": float(df["nonce_bit7"].mean()),
        "nonce_bit6_frac": float(df["nonce_bit6"].mean()),
        "years": [int(df.year.min()), int(df.year.max())],
    }
    (OUT / "GAP_TESTS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("saved", OUT / "GAP_TESTS.json")


if __name__ == "__main__":
    main()
