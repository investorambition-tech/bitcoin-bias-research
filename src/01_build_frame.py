#!/usr/bin/env python3
"""Build the 2009-2023 study frame (train + validation only)."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "REVERSE_LEARNING_STUDY" / "results"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = ROOT / "data" / "processed" / "BIAS_CONTROL_V1" / "TRAIN_BIAS_CONTROLLED.parquet"
VALID = ROOT / "data" / "processed" / "BIAS_CONTROL_V1" / "VALIDATION_BIAS_CONTROLLED.parquet"
HEADERS = ROOT / "data" / "verified" / "headers_verified.parquet"
POOLS = ROOT / "data" / "external" / "pool_ledger_v2"

UNKNOWN = {"", "unknown", "unknown pool", "unidentified", "unattributed", "none",
           "nan", "null", "no known pool"}


def load_pool_ledger() -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(str(POOLS / "*.csv.gz"))):
        d = pd.read_csv(path, dtype={"pool": "string", "ambiguous": "string"})
        d["source_file"] = Path(path).name
        frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    p["height"] = pd.to_numeric(p["height"], errors="raise").astype("int64")
    if p["height"].duplicated().any():
        dups = p.loc[p["height"].duplicated(keep=False), "height"].nunique()
        raise ValueError(f"duplicate pool-ledger heights: {dups}")
    p["pool_raw"] = p["pool"].astype("string").fillna("").str.strip().str.lower()
    amb = p["ambiguous"].astype("string").fillna("").str.strip().str.lower()
    p["pool_ambiguous"] = amb.isin(["1", "true", "yes", "y"])
    p["pool_known"] = (~p["pool_raw"].isin(UNKNOWN)) & (~p["pool_ambiguous"])
    p["pool_clean"] = np.where(p["pool_known"], p["pool_raw"], "unknown")
    return p[["height", "pool_clean", "pool_known", "pool_ambiguous", "source_file"]]


def main() -> None:
    h = pd.read_parquet(HEADERS).iloc[:781824].copy()
    h["height"] = h["height"].astype("int64")
    assert h["height"].iloc[0] == 0 and h["height"].iloc[-1] == 781823, h["height"].iloc[[0, -1]]

    pools = load_pool_ledger()
    h = h.merge(pools, on="height", how="left", validate="one_to_one")
    h["pool_clean"] = h["pool_clean"].fillna("unknown")
    h["pool_known"] = h["pool_known"].fillna(False).astype(bool)
    h["pool_ambiguous"] = h["pool_ambiguous"].fillna(False).astype(bool)

    weights = pd.concat([pd.read_parquet(TRAIN), pd.read_parquet(VALID)], ignore_index=True)
    weights = weights[["height", "BiasWeight", "BiasCore6", "BiasYear"]]
    h = h.merge(weights, on="height", how="left", validate="one_to_one")
    assert h["BiasWeight"].notna().all()

    ts = pd.to_datetime(h["timestamp"], unit="s", utc=True)
    h["year"] = ts.dt.year.astype("int16")
    h["quarter"] = ts.dt.quarter.astype("int8")
    h["month"] = ts.dt.month.astype("int8")
    h["dow"] = ts.dt.day_of_week.astype("int8")
    h["hour"] = ts.dt.hour.astype("int8")
    h["minute"] = ts.dt.minute.astype("int8")
    h["ts_mod_60"] = (h["timestamp"] % 60).astype("int16")
    h["ts_mod_300"] = (h["timestamp"] % 300).astype("int16")
    h["ts_mod_3600"] = (h["timestamp"] % 3600).astype("int16")
    h["ts_mod_86400"] = (h["timestamp"] % 86400).astype("int16")

    n = h["nonce"].to_numpy(dtype=np.uint32)
    h["nonce_low8"] = (n & 0xFF).astype("uint8")
    h["nonce_high8"] = (n >> 24).astype("uint8")
    h["nonce_low16"] = (n & 0xFFFF).astype("uint16")
    h["nonce_high16"] = (n >> 16).astype("uint16")
    h["nonce_popcount"] = np.array([int(x).bit_count() for x in n], dtype="uint8")
    h["nonce_trailing_zeros"] = np.array(
        [32 if x == 0 else (int(x) & -int(x)).bit_length() - 1 for x in n], dtype="uint8"
    )
    h["nonce_is_zero"] = (n == 0)
    h["nonce_is_max"] = (n == 0xFFFFFFFF)
    h["nonce_lower_half"] = (n < 0x80000000)
    h["nonce_small_16"] = (n < (1 << 16))
    h["nonce_small_20"] = (n < (1 << 20))

    h["interval"] = h["timestamp"].diff().fillna(0).astype("int64")
    h["interval_abs"] = h["interval"].abs()
    h["log2_difficulty"] = np.log2(h["difficulty"].clip(lower=1e-12))
    h["bits_direction"] = np.sign(h["bits"].diff()).fillna(0).astype("int8")

    for col, src in [("merkle_first4", "merkle_root"), ("merkle_last4", "merkle_root"),
                     ("prev_first4", "prev_hash"), ("prev_last4", "prev_hash")]:
        s = h[src].astype(str)
        part = s.str[:8] if "first" in col else s.str[-8:]
        h[col] = np.array([int(x, 16) for x in part], dtype="uint32")

    h["same_pool_as_prev"] = (
        h["pool_known"] & h["pool_known"].shift(1) & (h["pool_clean"] == h["pool_clean"].shift(1))
    )
    delta = h["nonce"].astype("int64").diff()
    h["nonce_delta_same_pool"] = np.where(h["same_pool_as_prev"].to_numpy(), delta.to_numpy(), np.nan)

    keep = [
        "height", "hash", "prev_hash", "merkle_root", "version", "timestamp", "bits",
        "difficulty", "nonce", "chainwork", "year", "quarter", "month", "dow", "hour",
        "minute", "ts_mod_60", "ts_mod_300", "ts_mod_3600", "ts_mod_86400",
        "nonce_low8", "nonce_high8", "nonce_low16", "nonce_high16", "nonce_popcount",
        "nonce_trailing_zeros", "nonce_is_zero", "nonce_is_max", "nonce_lower_half",
        "nonce_small_16", "nonce_small_20", "interval", "interval_abs", "log2_difficulty",
        "bits_direction", "merkle_first4", "merkle_last4", "prev_first4", "prev_last4",
        "pool_clean", "pool_known", "pool_ambiguous", "BiasWeight", "BiasCore6", "BiasYear",
        "same_pool_as_prev", "nonce_delta_same_pool",
    ]
    h[keep].to_parquet(OUT / "study_frame.parquet", index=False)

    print("rows", len(h))
    print("years", h["year"].min(), h["year"].max())
    print("pool known", int(h["pool_known"].sum()), f"{h['pool_known'].mean():.3%}")
    print("pool ambiguous", int(h["pool_ambiguous"].sum()))
    print("top pools")
    print(h.loc[h["pool_known"], "pool_clean"].value_counts().head(15).to_string())
    print("weights", h["BiasWeight"].describe().to_dict())
    print("saved", OUT / "study_frame.parquet")


if __name__ == "__main__":
    main()
