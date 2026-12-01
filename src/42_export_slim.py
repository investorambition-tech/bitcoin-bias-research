"""Export a slim, reusable slice of the twice-cleaned frame.

Columns: height, timestamp (unix seconds), nonce, bits, version, pool.
Rows: 781,824 blocks (2009-2023); the 2023-2026 holdout stays sealed.

Outputs (dist/):
  btc-nonce-slim-2009-2023.csv.gz   (universal)
  btc-nonce-slim-2009-2023.parquet  (zstd, compact)

Usage:
  python src/42_export_slim.py
"""
from __future__ import annotations

import gzip
import hashlib
import os
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "clean2_frame.parquet")
OUT = os.path.join(ROOT, "dist")

COLS = ["height", "timestamp", "nonce", "bits", "version", "pool_clean"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    table = pq.read_table(SRC, columns=COLS)
    table = table.rename_columns(
        ["height", "timestamp", "nonce", "bits", "version", "pool"]
    )
    # Stable ordering by height; drop the unknown-pool placeholder? Keep it,
    # consumers can filter pool != "unknown_pool".
    table = table.sort_by("height")

    n = table.num_rows
    max_ts = pc.max(table["timestamp"]).as_py()
    print(f"rows={n} max_timestamp={max_ts} ({time.strftime('%Y-%m-%d', time.gmtime(max_ts))})")

    # Parquet (zstd)
    pq_path = os.path.join(OUT, "btc-nonce-slim-2009-2023.parquet")
    pq.write_table(table, pq_path, compression="zstd", row_group_size=100_000)

    # CSV.gz (no index, minimal quoting)
    csv_path = os.path.join(OUT, "btc-nonce-slim-2009-2023.csv.gz")
    df = table.to_pandas()
    with gzip.open(csv_path, "wt", encoding="utf-8", compresslevel=9, newline="") as f:
        df.to_csv(f, index=False)

    for p in (pq_path, csv_path):
        print(f"{os.path.basename(p)}: {os.path.getsize(p)/1e6:.1f} MB  sha256={sha256(p)}")

    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
