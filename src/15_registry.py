#!/usr/bin/env python3
"""Lightweight evidence registry for the study (SQLite)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
SOURCES = {
    "solver_density": OUT / "SOLVER_DENSITY_SUMMARY.json",
    "crosschain_bch": OUT / "BCH_VS_BTC.json",
    "diffusion_boundary": OUT / "DIFFUSION_BOUNDARY.json",
    "backward_cvc5": OUT / "BACKWARD_CVC5_FRONTIER_V2.json",
    "comprehensive_cleaning": OUT / "CAUSAL_CLEANING_V2.json",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    db = OUT / "experiments.sqlite"
    con = sqlite3.connect(db)
    con.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            hypothesis TEXT,
            null_model TEXT,
            seed INTEGER,
            parameters TEXT,
            machine TEXT,
            source_sha256 TEXT,
            result TEXT,
            status TEXT,
            created_utc TEXT
        )
    """)
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_experiments_name ON experiments(name)")
    machine = "i5-4590S / GTX 1660 Ti 6GB / 32GB DDR3 / Windows 10"
    now = datetime.now(timezone.utc).isoformat()
    records = [
        ("v5_template_density", "Template density predicts full-round hits",
         "random oracle / uniform template density", 20261127,
         "9,037,056 templates; 2^20 samples; 9.476T hashes",
         "lift=0.9948; CI [0.9826,1.0071]; p=0.799; not confirmed", "negative"),
        ("exact_sweep_clean1", "Any real template has 100x density at 32 bits",
         "Poisson(1) after removing the known real nonce", 20261127,
         "56 templates x 2^32 nonces", "48/56 random wins; max 4; Holm=1.0", "negative"),
        ("exact_sweep_clean2", "Any twice-cleaned template has 100x density",
         "Poisson(1) after removing the known real nonce", 20261127,
         "15 templates x 2^32 nonces", "16/15 wins; max 2; Holm=1.0", "negative"),
        ("byte_class_density", "Nonce byte class biases hash density",
         "uniform 256 classes", 20261127, "8 templates x 2^32; 16/20-bit targets",
         "low16 p=0.310; high16 p=0.546; low20 p=0.807; high20 p=0.627", "negative"),
        ("bit_density", "Any nonce bit biases hash density",
         "uniform 32 bits / mod16", 20261127, "4 templates x 2^32; 16-bit target",
         "262,658 wins; bit p=0.995; mod16 p=0.417", "negative"),
        ("ml_nonce_prediction", "Header features predict nonce properties",
         "time-split baseline / majority", 20261127,
         "586,368 train; 195,456 test; CleanWeight", "AUC 0.4979-0.5012; balanced ~0.50", "negative"),
        ("temporal_patterns", "Monthly/quarterly recurrence",
         "calendar-day Poisson / uniform", 20261127, "669,377 blocks, 2011-2022",
         "Feb +3.0%; Q4 -2.3%; small and environmental", "artifact"),
        ("pool_fingerprints", "Pools have stable low8<8 fingerprint",
         "pool-year weighted baseline", 20261127, "twice-cleaned, cap=8",
         "no pool with >=4 years and >=1.2x", "artifact"),
        ("hash_target_uniformity", "Winning hashes are uniform conditional on success",
         "Uniform(0,1)", 20261127, "781,824 blocks", "KS=0.00077; p=0.741", "negative"),
        ("miner_fingerprints", "Nonce bit 7 / version rolling are behavioral",
         "50% bit / no version rolling", 20261127, "781,824 blocks",
         "bit7=42.0%; version rolling 90.6% in 2023", "fingerprint"),
        ("round_contribution", "Reduced-round digest predicts full-round target",
         "AUC=0.5; capture@1%=1%", 20261127, "3 headers x 2^20 nonces; r=1..64",
         "AUC~0.50 for r<64; nonce influence starts at r=4", "negative"),
        ("rule_search", "A cheap nonce rule beats chance at 64 rounds",
         "permutation null / Bonferroni", 20261127,
         "1,792 rules; 2 train + 2 test templates; 2^18 nonces",
         "best test lift 3.98x; Bonferroni over 1,792 = 1.0", "artifact"),
        ("linear_reduced", "A linear/affine approximation survives >=6 rounds",
         "max |corr| ~ sqrt(2 log 8192 / N)", 20261127,
         "3 headers x 2^18; r=4..64; 32 x 256 bits; pair scan 2^19",
         "r=4 max corr 1.0; r=5 0.0172 at 2^18 but 0.0076 at 2^19; pairs 0.0107 but 8 headers inconsistent; r>=6 null",
         "reduced-round-only"),
        ("backward_z3", "Backward SMT finds a nonce at >=6 reduced rounds",
         "z3 timeout 60s", 20261127,
         "reduced SHA256d; target 16 bits; r=4,5,6,8,12,16",
         "r=4 sat in 6.6s; r=5 and r>=6 timeout", "reduced-round-only"),
        ("implementation_rng", "Weak RNG / nonce reuse is present",
         "uniform collisions 71.2", 20261127,
         "781,824 blocks; duplicates, runs, timestamps",
         "78 dup vs 71 expected; 0 pool/year reuse; 0 sequential", "negative"),
        ("network_strategy", "Pools show non-independent streakiness",
         "year-share independence", 20261127,
         "781,824 blocks; same-pool pairs, intervals",
         "80,059 vs 72,330 expected; intervals non-exponential; rolling 90.8% 2023",
         "network-signal"),
        ("exact_sweep_1000", "1,000-template closure at 24 bits",
         "Poisson(256) / conditional binomial", 20261127,
         "1,000 templates x 2^32",
         "24-bit 255,580/256,000 (0.9984, p=0.406); max 307; 28-bit candidate 35 vs 16",
         "negative-candidate"),
        ("exact_sweep_2010_500", "The 2010 28-bit candidate replicates",
         "Poisson(16); independent 500 templates", 20261129,
         "500 x 2^32; excludes the 1,000 sweep",
         "28-bit 8,105/8,000 (1.013, p=0.240); combined 567 1.018 (p=0.091); not replicated",
         "negative"),
        ("backward_cvc5", "cvc5 extends the reduced-round SMT frontier",
         "60s timeout; target 8-24 bits", 20261129,
         "reduced SHA256d; r=4..22; bits 8,12,16,20,24; headers 446033 and 733623",
         "22 at 8-bit (24 timeout); 12 at 12-bit; 6 at 16-bit (56s, then 16s); 4 at 20-bit; 24-bit timeout; r=5/16 flips sat/timeout; z3 4 at 16-bit",
         "reduced-round-only"),
        ("diffusion_boundary", "ANF/linear/differential/SMT share one boundary",
         "ANF degree; max linear corr; HD; SMT 16-bit", 20261129,
         "r=1..8; N=2^18/2^19; header 733623 and 466679",
         "ANF=4 (16-var ceiling); linear/diff=5 but template-specific pair/sign; SMT=5-6 and run-dependent; no universal 5-round distinguisher",
         "partial"),
        ("solver_density", "cvc5 solve time predicts template density",
         "Spearman on solved subset; Mann-Whitney sat vs timeout", 20261129,
         "45 templates; r=5; 16-bit; 20s; 24/28/32-bit density",
         "14/45 sat; rho 0.391 (p=0.167) 24-bit, 0.038 (p=0.898) 28-bit, 0.657 (p=0.011) 32-bit but MWU p=0.804; censored, not robust",
         "inconclusive"),
        ("neural_distinguish", "Neural differential distinguisher for reduced-round SHA-256d",
         "MLP vs random on output differences; fixed header", 20261130,
         "r=4..8; deltas 1,128,65536; 100k samples each",
         "r=4 1.000; r=5 MLP 0.64-0.84; r=6 MLP 0.572-0.579; r=7 0.573-0.575; r=8 0.573-0.575; logreg ~0.50-0.51 for r>=6",
         "reduced-round-only"),
        ("comprehensive_cleaning", "Pool/year composition explains the observed nonce fingerprints",
         "cell-uniform reweighting + negative controls + E-values", 20261130,
         "781,824 blocks; IPW, entropy balancing, GREG, TMLE, CBPS, PC-skeleton, cluster bootstrap",
         "bit7 0.420->0.437 (all CIs below 0.5); low8=0 0.0077->0.0059 (null 0.0039); prev_hash bits 0.500 (controls pass); EB ESS 241,852 vs IPW 11,667; CBPS overlap fails; TMLE==IPW; fingerprints survive composition cleaning",
         "negative"),
    ]
    for name, hyp, null, seed, params, result, status in records:
        src = SOURCES.get(name)
        if src is None:
            src = next((p for p in (OUT / f"{name}.json", OUT / f"{name}.csv") if p.exists()), None)
        con.execute(
            "INSERT OR REPLACE INTO experiments (name,hypothesis,null_model,seed,parameters,machine,source_sha256,result,status,created_utc)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (name, hyp, null, seed, params, machine, sha(src) if src else None,
             result, status, now),
        )
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
    print("records", n, "db", db)
    for row in con.execute("SELECT name,status,result FROM experiments"):
        print(row)


if __name__ == "__main__":
    main()
