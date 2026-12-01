#!/usr/bin/env python3
"""Fetch 300 BCH headers across 2017-2023 via Blockchair."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"

BATCHES = [(480000 + i * 22000, 480000 + i * 22000 + 19) for i in range(15)]
FIELDS = ["id", "hash", "time", "version", "nonce", "bits", "difficulty"]


def main() -> None:
    rows = []
    for k, (a, b) in enumerate(BATCHES):
        url = f"https://api.blockchair.com/bitcoin-cash/blocks?q=id({a}..{b})&limit=20"
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "research"})
            r.raise_for_status()
            data = r.json().get("data", [])
        except Exception as e:
            print("batch", a, b, "error", type(e).__name__, e, flush=True)
            continue
        for x in data:
            rows.append({f: x.get(f) for f in FIELDS})
        print(f"[{k+1}/{len(BATCHES)}] {a}-{b}: {len(data)} blocks", flush=True)
        time.sleep(1.2)
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values("id")
    df.to_csv(OUT / "BCH_HEADERS.csv", index=False)
    print("rows", len(df), "height", df.id.min(), df.id.max())
    print("years", pd.to_datetime(df.time).dt.year.value_counts().sort_index().to_string())
    print("saved", OUT / "BCH_HEADERS.csv")


if __name__ == "__main__":
    main()
