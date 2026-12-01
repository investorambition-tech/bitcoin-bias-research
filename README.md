# Reverse Learning Study — Bitcoin Nonce Bias Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Comprehensive study: Does SHA-256d have a detectable bias that could reduce mining attempts?**
> **Answer: No. 16.53 trillion hashes, 1,643 exhaustive 2³² sweeps, 25 experiments.**

---

## Quick Start

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Fetch checksum-verified inputs (156 MB)
powershell -File get_inputs.ps1

# 4. Run the analysis pipeline (replays shipped results)
powershell -File run_all.ps1

# (Optional) Re-run exhaustive GPU sweeps from scratch:
# powershell -File run_sweeps.ps1
```

> Exact sweeps (`src/03`) need an NVIDIA GPU + CUDA (`numba.cuda`); the rest runs on CPU. `run_all.ps1` is PowerShell and assumes Windows paths.

> **Data:** a 781,824-row slim dataset is attached to the `v1.0.0` release, and every input needed to re-run the pipeline is in `btc-bias-repro-inputs-2009-2023.zip` (156 MB). Fetch it with `.\get_inputs.ps1` (checksum-verified), then run `.\run_all.ps1`. Details and checksums: `DATA.md` §6.

---

## What This Study Does

This study investigates whether SHA-256d (used in Bitcoin mining) has a detectable bias that could reduce the number of mining attempts needed to find a valid block.

### Key Question
Can a miner find blocks with **fewer attempts** by exploiting patterns in nonce values, header fields, or hash outputs?

### Answer
**No.** After 16.53 trillion hashes — **7.06T** in 1,643 exhaustive 2³² sweeps plus **9.48T** in a 9,037,056-template density scan — no detectable SHA-256d bias exists at the tested scale (8–32 bits). All observed nonce patterns are **behavioral** (scan-policy artifacts), not cryptographic biases.

---

## Study Structure

```
.                         # repository root
├── src/                    # 44 analysis scripts (incl. V5 template-density scan)
├── results/                # CSV/JSON outputs (parquet files excluded)
├── REPORTS/                # 15 reports (8 main + supporting notes)
├── PREREGISTRATION.md      # Pre-registered hypotheses
├── FINAL_STATUS.md         # Final status summary
├── DATA.md                 # Dataset dictionary + input instructions
├── DATA_MANIFEST.md        # SHA256 manifest
├── run_all.ps1             # Full reproduction script
├── get_inputs.ps1          # Downloads checksum-verified reproduction inputs
└── requirements.txt        # Python dependencies
```

---

## Key Results

| Question | Result | Evidence |
|---|---|---|
| 100× template density? | **No** | Max 6 wins (1,000-template closure; Holm 1.0) |
| 24-bit mean deviation? | **No** | 255,580/256,000 = 0.9984 (p=0.406) |
| Header bias? | **No** | p=0.954/0.367 |
| Neural distinguisher? | r=4 perfect; r=5 0.64–0.84; r=6–8 ~0.57 | reduced-round only |
| RNG weakness? | **No** | 78 duplicates vs 71 expected |
| Network advantage? | **No** | streakiness only |
| Comprehensive cleaning? | **No shortcut** | bit7 0.420→0.437 (CI < 0.5) |
| Forensics (change-points)? | **83 z>2 flags** across 29 pools; 0 consensus | candidate signal |

---

## Scope and Limitations

- **Bit thresholds are not network difficulty.** The 8–32-bit targets are partial-prefix tests used to measure nonce density; Bitcoin's network predicate is orders of magnitude harder. A bias at these levels would be necessary but not sufficient for a mining shortcut — and none was found.
- **The 2023–2026 holdout is sealed.** All results use 781,824 headers (2009 → 2023-03-21). The full header file contains 977,281 headers (→ 2026), but blocks ≥ 781,824 were never analyzed.
- **A negative result is not a proof of impossibility.** It bounds the effect size within the tested families, thresholds, and sample size; it does not rule out a future shortcut.

---

## Reports

| Report | Content |
|---|---|
| `REPORTS/PAPER_REVERSE_LEARNING.md` | Full scientific paper |
| `REPORTS/COMPREHENSIVE_CLEANING_REPORT.md` | Causal cleaning + re-tests |
| `REPORTS/CROSSDISCIPLINARY_LIGHT_REPORT.md` | Seismology + fractional + physics + decision framework |
| `REPORTS/FORENSICS_REPORT.md` | Pool forensics + change-points |
| `REPORTS/GITHUB_COMPARISON_REPORT.md` | Comparison with GitHub studies |
| `REPORTS/DIFFUSION_BOUNDARY_REPORT.md` | H-A: ANF/linear/differential/SMT |
| `REPORTS/SOLVER_DENSITY_BRIDGE.md` | H-B: solver time vs density |
| `REPORTS/CROSSCHAIN_BCH_REPORT.md` | H-C: BCH replication |

---

## Methods

1. **Exact enumeration**: 1,643 templates × 2³² nonces (7.06T hashes), plus 9,037,056 templates × 2²⁰ samples (9.48T hashes)
2. **SMT solvers**: cvc5 (22@8-bit, 12@12-bit, 6@16-bit) + z3
3. **Neural distinguishers**: MLP (sklearn) on reduced-round SHA-256d
4. **Causal cleaning**: IPW, Entropy Balancing, GREG, TMLE, CBPS
5. **Cross-disciplinary**: seismology (ETAS/Omori, Gutenberg-Richter), fractional (Hurst/DFA/MF-DFA, p-adic, continued fractions), extreme-value theory (GPD). RMT and transfer entropy were considered but **not run** (documented in §5.16).
6. **Forensics**: change-point detection, population fingerprinting, network health

---

## The "Light" (Research Opportunity)

Since no hash-level shortcut was found in the tested families, the research opportunity is in **forensics**:

1. **Change-point detection** — 83 z>2 flags across 29 pools (firmware/policy shifts); 0 consensus across PELT/Binseg/BottomUp, so these are candidates, not confirmed breaks
2. **Population fingerprinting** — stable pool fingerprints (CV ≈ 0.06)
3. **Network health monitoring** — nonce entropy shifts, pool takeovers

**Per-block attribution is NOT feasible** (1.10× lift, not useful).

---

## Requirements

- Python 3.10+
- numpy, pandas, scipy, scikit-learn, statsmodels, pywt, ruptures
- See `requirements.txt` for full list
- ~5 hours for full pipeline (GPU recommended for exact sweeps)

---

## License

MIT License — see [LICENSE](LICENSE)

---

## Citation

If you use this work, please cite:

```
Reverse Learning Study: Bitcoin Nonce Bias Analysis (2026)
https://github.com/investorambition-tech/bitcoin-bias-research
```

---

## Companion: Hash Bias Research Framework

Reusable, installable Python library extracted from this study:
https://github.com/investorambition-tech/hash-bias-research-framework
(`pip install hashbias`). See `CORRECTIONS.md` for the endianness note.

- Data: Bitcoin blockchain (2009–2023), 781,824 blocks
- Tools: Python, numpy, scipy, scikit-learn, statsmodels, cvc5, z3
- Cross-chain: Bitcoin Cash (BCH) via Blockchair API
- Related work: SensePost (2017), Farside/BitMEX (2019), Coin Metrics (2019-2020), nbertol (2020), bfl-asic (2023), prof-faustus (2026)