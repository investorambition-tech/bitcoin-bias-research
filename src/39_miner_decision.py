#!/usr/bin/env python3
"""Decision framework for a small miner (1 TH/s): solo vs pool, variance, ruin.

No hash shortcut exists (the rest of the study).  This script quantifies the
only remaining levers: hardware efficiency, pool fee, and payout variance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"

# --------------------------------------------------------------------------- #
# Network state (2023 median from clean2_frame)
# --------------------------------------------------------------------------- #
df = pd.read_parquet(
    OUT / "clean2_frame.parquet",
    columns=["timestamp", "difficulty", "pool_clean"],
)
latest = df[df["timestamp"] == df["timestamp"].max()].iloc[0]
diff_latest = float(latest["difficulty"])
# expected seconds per block at difficulty diff_latest for hashrate H (H/s)
# time = difficulty * 2^48 / H   (Bitcoin: difficulty 1 => 2^48 hashes)
HASHRATE_1TH = 1e12
sec_per_block_solo = diff_latest * (2 ** 32) / HASHRATE_1TH
blocks_per_year_solo = 365.25 * 24 * 3600 / sec_per_block_solo

# Poisson probability of at least one block in T years
def prob_at_least_one(T):
    lam = blocks_per_year_solo * T
    return 1.0 - math.exp(-lam)

# --------------------------------------------------------------------------- #
# Pool decision: PPS vs PPLNS variance for a 1 TH/s miner
# --------------------------------------------------------------------------- #
# Assume a pool with total hashrate H_pool and fee f.  The miner's share s = h/H_pool.
# Daily expected payout (BTC) = (h / network_hashrate) * blocks_per_day * reward
# We normalise to "blocks per year" units for the miner.
network_hashrate = diff_latest * (2 ** 32) / 600.0  # H/s at 10-min target
blocks_per_day = 144.0
miner_share = HASHRATE_1TH / network_hashrate

# Variance of daily payout:
# - PPS: pool pays per share; variance ~0 for the miner (pool absorbs variance).
# - PPLNS: variance = miner_share * (1-miner_share) * blocks_per_day (binomial).
# - Solo: variance = blocks_per_day * miner_share * (1-miner_share) but scaled to solo scale.
pps_daily_mean = miner_share * blocks_per_day
pplns_daily_var = miner_share * (1 - miner_share) * blocks_per_day
pplns_daily_sd = math.sqrt(pplns_daily_var)
solo_daily_mean = miner_share * blocks_per_day
solo_daily_sd = math.sqrt(miner_share * (1 - miner_share) * blocks_per_day)

# Time to first payout (days) for each mode
# PPS: ~1 day (daily payout). PPLNS: depends on luck; mean ~ 1/(miner_share*blocks_per_day) days
# Solo: mean = 1/(miner_share*blocks_per_day) days = sec_per_block_solo/86400
solo_days_to_first = sec_per_block_solo / 86400.0

# Risk of ruin: probability of zero blocks in T years under solo (Poisson)
def ruin_prob(T):
    return math.exp(-blocks_per_year_solo * T)

# Fee sensitivity: effective daily BTC for a given fee f (fraction)
def effective_daily(fee):
    return pps_daily_mean * (1 - fee)

fees = [0.0, 0.01, 0.02, 0.03, 0.05]
fee_table = [{"fee": f, "daily_blocks_equiv": effective_daily(f)} for f in fees]

# --------------------------------------------------------------------------- #
# Pool concentration from data
# --------------------------------------------------------------------------- #
pool_counts = df["pool_clean"].value_counts()
top10 = pool_counts.head(10)
# Herfindahl
shares = (pool_counts / pool_counts.sum()).to_numpy()
hhi = float(np.sum(shares ** 2))

# --------------------------------------------------------------------------- #
# Save
# --------------------------------------------------------------------------- #
out = {
    "network_difficulty_latest": diff_latest,
    "network_hashrate_Hps": network_hashrate,
    "miner_hashrate_Hps": HASHRATE_1TH,
    "miner_network_share": miner_share,
    "solo_sec_per_block": sec_per_block_solo,
    "solo_blocks_per_year": blocks_per_year_solo,
    "solo_days_to_first_block": solo_days_to_first,
    "solo_prob_at_least_one_block_1yr": prob_at_least_one(1),
    "solo_prob_at_least_one_block_5yr": prob_at_least_one(5),
    "solo_prob_at_least_one_block_10yr": prob_at_least_one(10),
    "solo_ruin_10yr": ruin_prob(10),
    "pps_daily_mean_blocks_equiv": pps_daily_mean,
    "pplns_daily_sd_blocks": pplns_daily_sd,
    "solo_daily_sd_blocks": solo_daily_sd,
    "fee_table": fee_table,
    "hhi_pool_share": hhi,
    "top10_pools": top10.to_dict(),
    "n_pools": int(len(pool_counts)),
}
(OUT / "MINER_DECISION.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

print(json.dumps(out, indent=2))
print()
print("=== Practical summary ===")
print(f"Solo: 1 block every {solo_days_to_first/365.25:,.0f} years")
print(f"P(blocks>=1 in 10yr solo) = {prob_at_least_one(10)*100:.4f}%")
print(f"Miner share of network = {miner_share:.3e}")
print(f"PPS daily mean (blocks-equiv) = {pps_daily_mean:.6e}")
print(f"PPLNS daily sd = {pplns_daily_sd:.6e}")
print(f"HHI pool share = {hhi:.4f} (top10 = {top10.sum()/pool_counts.sum()*100:.1f}% of blocks)")