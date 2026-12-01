#!/usr/bin/env python3
"""Compare BCH (300 headers) with BTC (2017-2023) on behavioral fingerprints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"


def feats(df: pd.DataFrame, nonce_col="nonce", version_col="version") -> pd.DataFrame:
    n = df[nonce_col].to_numpy(dtype=np.uint32)
    v = df[version_col].to_numpy(dtype=np.uint32)
    return pd.DataFrame({
        "bit7": ((n >> 7) & 1).astype(bool),
        "low8_0": (n & 0xFF) == 0,
        "low8_lt8": (n & 0xFF) < 8,
        "version_rolling": (v & 0x1FFFE000) != 0,
        "version_low16": (v & 0xFFFF) != 0,
    })


def compare(a: pd.Series, b: pd.Series) -> dict:
    n1 = len(a); n2 = len(b)
    p1 = float(a.mean()); p2 = float(b.mean())
    p = (a.sum() + b.sum()) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else np.inf
    z = (p1 - p2) / se if se > 0 else 0.0
    return {"bch": p1, "btc": p2, "n_bch": n1, "n_btc": n2,
            "diff": p1 - p2, "z": float(z), "p": float(2 * norm.sf(abs(z)))}


def main() -> None:
    bch = pd.read_csv(OUT / "BCH_HEADERS.csv")
    bch["year"] = pd.to_datetime(bch.time).dt.year
    bch = bch[(bch.year >= 2017) & (bch.year <= 2023)].reset_index(drop=True)
    btc = pd.read_parquet(OUT / "clean2_frame.parquet", columns=["year", "nonce", "version"])
    btc = btc[(btc.year >= 2017) & (btc.year <= 2023)].reset_index(drop=True)

    fb = feats(bch); ft = feats(btc)
    rows = []
    for col in fb.columns:
        for y in range(2017, 2024):
            a = fb.loc[bch.year == y, col]
            b = ft.loc[btc.year == y, col]
            r = compare(a, b); r.update({"feature": col, "year": y}); rows.append(r)
        r = compare(fb[col], ft[col]); r.update({"feature": col, "year": "all"}); rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "BCH_VS_BTC.csv", index=False)
    print(out.to_string(index=False))
    summary = {"bch_blocks": len(bch), "btc_blocks": len(btc),
               "years": [int(bch.year.min()), int(bch.year.max())],
               "overall": out[out.year == "all"].to_dict(orient="records")}
    (OUT / "BCH_VS_BTC.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved", OUT / "BCH_VS_BTC.csv")


if __name__ == "__main__":
    main()
