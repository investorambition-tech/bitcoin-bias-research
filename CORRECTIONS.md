# Corrections and Known Issues

## 1. Endianness in `src/03_exact_sweep.py` (corrected 2026-12)

**What was wrong.** The published code used `q = s[0]` (first 32-bit word of SHA-256d) as the density threshold. The mining-relevant prefix is the *last* word `s[7]` (top 32 bits of the little-endian integer that Bitcoin compares against the target). For the real block nonce, `s[7] == 0` (guaranteed, because the target is ~2^208); `s[0]` is not.

**Evidence.** For the genesis header, the real nonce gives `H0 = 0x6fe28c0a` (non-zero) and `H7 = 0x00000000`. The published result files (`EXACT_SWEEP_*.csv`) have **zero** templates with 0 hits at 32 bits, which is impossible for a uniform `s[0]` sweep (Poisson(1) ⇒ ~37% of 1,000 templates with 0 hits) but expected for an `s[7]` sweep (real nonce guaranteed). Hence the published numbers were produced by a version using `s[7]`, while the committed code used `s[0]`.

**Impact on numbers.** None. The published CSVs (mean corrected 0.963 at 32 bits, max 6, p=0.242) are consistent with the `s[7]` version and remain valid. `src/06_correct_exact.py` subtracts 1 per template (the real nonce), which is correct for `s[7]`.

**Fix.** `src/03_exact_sweep.py` now uses `q = s[7]`. `src/04/05` keep `_bswap(s[7])` (a distinct, complementary byte-class test) with an explanatory comment. No result files were regenerated.

## 2. Change-point counts

The 83 values reported earlier were `|z|>2` flags across 29 pools, not consensus change-points. `ruptures` (PELT/Binseg/BottomUp) gives 0 consensus. Documentation now says "83 z>2 flags; 0 consensus".

## 3. 9.476 T density scan now published

The V5 template-density scan (9,037,056 templates × 2^20) was previously only registered in `15_registry.py`. The code (`src/43_template_density.py`) and the aggregated archive (`V5_COMPLETE.zip`, 87 MB) are now published. Result: lift 0.9948, 95% CI [0.9826, 1.0071], P=0.799 — no edge. 100× unsupported.

## 4. Reproducibility modes

`run_all.ps1` replays the analysis on shipped results (GPU sweeps commented out). `run_sweeps.ps1` (new) re-runs the exhaustive sweeps. `03_exact_sweep.py` gained `--force` to ignore a stale output CSV.

## 5. Scope

Bit thresholds (8–32) are partial-prefix tests, not Bitcoin's network difficulty (~2^76). The 2023–2026 holdout (781,824–977,280) remains sealed. A negative result is not a proof of impossibility.