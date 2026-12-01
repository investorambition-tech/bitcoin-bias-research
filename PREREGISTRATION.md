# Pre-registration — Reverse Learning in Bitcoin Mining

**Date:** 2026-11-27
**Author:** research agent
**Data:** `data/verified/headers_verified.parquet` rows 0–781,823 (heights 0–781,823; 2009–2023) + `data/external/pool_ledger_v2/*.csv.gz`.
**Sealed:** heights 781,824–977,280 (the 20% holdout) will not be opened.
**Goal:** Test whether any nonce/header/temporal pattern recurs across years and survives scan-policy controls; estimate whether a single exploitable pattern exists.

## Splits

| Split | Heights | Years | Use |
|---|---|---|---|
| Discovery | 0–586,367 | 2009–2019 | Candidate generation, effect estimation |
| Validation | 586,368–781,823 | 2019–2023 | Independent replication |
| Holdout | 781,824–977,280 | 2023–2026 | **Sealed; not used** |

Because the split is chronological, the validation period is genuinely out-of-sample in time.

## Candidate families (fixed before analysis)

### F1: Nonce residue classes
- `nonce mod m` for `m ∈ {2,3,4,5,7,8,10,16,32,64,100,256,1000}`.
- Each residue is a separate candidate; family size = sum of m = 1,513.
- Test: observed count vs expected under the scan-policy-weighted null.

### F2: Nonce bit positions
- Bits 0–31, each tested for P(bit=1)=0.5.
- Family size = 32.

### F3: Nonce byte values
- Low byte (0–255) and high byte (0–255), each value vs expected.
- Family size = 512.

### F4: Nonce ranges
- Quartiles, octiles, lower/upper half, `< 2^16`, `< 2^20`, `> 2^32 - 2^16`.
- Family size ≈ 12.

### F5: Temporal windows
- Hour of day (24), day of week (7), month (12), quarter (4).
- Timestamp mod 60, 300, 3600, 86400 (each residue tested only if count ≥ 30).
- Family size ≈ 47 + residues with support.

### F6: Header features
- Version bits 0–31 (32).
- `bits`/difficulty transition direction (2).
- Merkle-root first/last 4 bytes: low/high bit (4).
- Previous-hash first/last 4 bytes: low/high bit (4).
- Inter-block interval quartile (4).
- Family size ≈ 46.

### F7: Pool fingerprints
- Per-pool nonce median/mean/low-byte distribution vs other pools.
- Pools with ≥ 1,000 blocks in both discovery and validation.
- Family size = number of eligible pools × 4 statistics.

### F8: Cross-block patterns
- Same-pool consecutive blocks: nonce difference distribution (mod 2^32), monotonicity, reuse.
- Nonce reuse anywhere in the dataset.
- Family size ≈ 6.

### F9: ML predictability
- Targets: nonce high byte, nonce mod 16, pool identity, nonce lower/upper half.
- Features: timestamp, version, bits, difficulty, merkle-root bits, prev-hash bits, height, interval, time features. **Nonce excluded from features.**
- Time-series split: train 2009–2019, test 2019–2023.
- Family size = 4 targets × 3 model classes.

**Total pre-registered family size:** ≈ 2,200 tests. Holm correction within each family; a global FDR check via Benjamini–Hochberg across families.

## Null model: scan-policy control

The raw winning-nonce distribution is **not** uniform because miners scan nonces and stop at the first success. To avoid re-discovering scan policy, each candidate is tested against a **scan-policy null**:

1. **Weighted null:** use `BiasWeight` from `BIAS_CONTROL_V1` (inverse frequency of nonce core bits 6,7,28,29,30,31 within year × pool × quarter). This balances the known scan-policy covariates.
2. **Permutation null:** permute nonce values within year × pool × quarter strata, preserving the marginal distribution but breaking any hash-specific association. Repeat 1,000 times for the top candidates.
3. **Synthetic scan null:** simulate winning nonces from a sequential scan with a random base and a geometric stopping time calibrated to the observed block rate; run the same pipeline. This estimates the false-positive rate of the whole search.

A candidate is **not** considered evidence if it disappears under the weighted/permutation null.

## Success criteria (all must hold)

1. Discovery effect: `p < 0.01` after Holm within its family.
2. Validation replication: same sign, `p < 0.05` (one-sided).
3. Recurrence: same sign and `p < 0.05` in **≥ 4 distinct calendar years**.
4. Effect size: lift ≥ 1.20 or ≤ 0.80 (not a 1.01x artifact).
5. Robustness: survives the permutation null (`p < 0.01`) and is not explained by pool composition or time-of-day.
6. Practical relevance: the pattern selects at most 20% of nonces; otherwise the lift is not useful.

A candidate meeting all six is a **confirmed recurring pattern**. A candidate meeting 1–2 but failing 3–6 is a **statistical artifact / scan-policy effect**.

## Stopping rules

- If the null-calibration pipeline produces ≥ 1 false positive per 2,200 tests at the same threshold, the threshold is recalibrated before interpreting any result.
- If no candidate meets all six criteria, the study concludes **no recurring exploitable pattern in the tested families**; this is a valid negative result.
- No candidate is tested on the sealed holdout.

## What counts as "one pattern is enough"

The user's criterion: a pattern that repeats at least 4 times per year across years. Operationally:
- For a nonce class, "4 times per year" is satisfied if the class contains ≥ 4 winning blocks in each of ≥ 4 years.
- For a temporal window, it must contain ≥ 4 blocks per year in ≥ 4 years and show a consistent lift.
- For a pool fingerprint, it must be present in ≥ 4 years for that pool.

## Deliverables

- `PREREGISTRATION.md` (this file)
- `results/study_frame.parquet`
- `results/F1_nonce_residues.csv` … `results/F9_ml.csv`
- `results/NULL_CALIBRATION.json`
- `reports/REVERSE_LEARNING_REPORT.md`
- `src/*.py` (reproducible)
