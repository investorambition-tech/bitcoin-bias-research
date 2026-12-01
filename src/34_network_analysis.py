#!/usr/bin/env python3
"""Extended network/strategy analysis on the twice-cleaned frame."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
FRAME = OUT / "clean2_frame.parquet"


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.size == 0 or x.sum() == 0:
        return float("nan")
    cum = np.cumsum(x)
    return float((2 * np.arange(1, x.size + 1) * x).sum() / (x.size * x.sum()) - (x.size + 1) / x.size)


def main() -> None:
    df = pd.read_parquet(FRAME)
    df = df[df.pool_known == True].copy() if "pool_known" in df else df.copy()

    # 1) Pool concentration by year
    conc_rows = []
    for year, g in df.groupby("year"):
        shares = g["pool_clean"].value_counts(normalize=True).to_numpy()
        hhi = float((shares ** 2).sum())
        conc_rows.append({
            "year": int(year),
            "blocks": int(len(g)),
            "pools": int(g["pool_clean"].nunique()),
            "top1_share": float(shares[0]) if shares.size else float("nan"),
            "top3_share": float(shares[:3].sum()) if shares.size else float("nan"),
            "hhi": hhi,
            "gini": gini(shares),
        })
    conc = pd.DataFrame(conc_rows).sort_values("year")
    conc.to_csv(OUT / "NETWORK_CONCENTRATION.csv", index=False)

    # 2) Same-pool transitions by year
    trans_rows = []
    for year, g in df.groupby("year"):
        g = g.sort_values("height")
        same = g["same_pool_as_prev"].astype(bool).to_numpy() if "same_pool_as_prev" in g else None
        if same is None:
            same = (g["pool_clean"].to_numpy()[1:] == g["pool_clean"].to_numpy()[:-1])
        rate = float(np.mean(same)) if same.size else float("nan")
        # expected under independence = sum p_i^2
        shares = g["pool_clean"].value_counts(normalize=True).to_numpy()
        expected = float((shares ** 2).sum())
        trans_rows.append({"year": int(year), "same_pool_rate": rate,
                          "expected_independence": expected,
                          "excess": rate - expected if np.isfinite(rate) else float("nan")})
    trans = pd.DataFrame(trans_rows).sort_values("year")
    trans.to_csv(OUT / "NETWORK_TRANSITIONS.csv", index=False)

    # 3) Interval distribution vs exponential by year
    iv_rows = []
    for year, g in df.groupby("year"):
        iv = g["interval"].dropna().to_numpy(dtype=float)
        iv = iv[iv > 0]
        if iv.size < 100:
            continue
        rate = 1.0 / iv.mean()
        ks = kstest(iv, "expon", args=(0, 1.0 / rate))
        iv_rows.append({"year": int(year), "n": int(iv.size),
                        "mean_interval": float(iv.mean()),
                        "ks_stat": float(ks.statistic),
                        "ks_p": float(ks.pvalue)})
    ivdf = pd.DataFrame(iv_rows).sort_values("year")
    ivdf.to_csv(OUT / "NETWORK_INTERVALS.csv", index=False)

    # 4) Version rolling and nonce bit7 by pool (top 15 pools overall)
    top_pools = df["pool_clean"].value_counts().head(15).index.tolist()
    vp_rows = []
    for pool in top_pools:
        g = df[df["pool_clean"] == pool]
        vp_rows.append({
            "pool": pool,
            "blocks": int(len(g)),
            "years": int(g["year"].nunique()),
            "bit7_mean": float(((g["nonce"].to_numpy() >> 7) & 1).mean()),
            "version_rolling_rate": float((g["version"].to_numpy() & 0x1FFFE000 != 0).mean()) if len(g) else float("nan"),
            "low8_zero_rate": float((g["nonce"].to_numpy() & 0xFF == 0).mean()),
        })
    vp = pd.DataFrame(vp_rows).sort_values("blocks", ascending=False)
    vp.to_csv(OUT / "NETWORK_POOL_FINGERPRINTS.csv", index=False)

    summary = {
        "rows": int(len(df)),
        "years": [int(df["year"].min()), int(df["year"].max())],
        "concentration": conc.to_dict(orient="records"),
        "transitions": trans.to_dict(orient="records"),
        "intervals": ivdf.to_dict(orient="records"),
        "pool_fingerprints": vp.to_dict(orient="records"),
    }
    (OUT / "NETWORK_ANALYSIS_V2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved network analysis files")
    print(conc.tail(5).to_string(index=False))
    print(trans.tail(5).to_string(index=False))
    print("top pools:")
    print(vp.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
