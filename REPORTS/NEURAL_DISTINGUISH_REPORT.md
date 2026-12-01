# Option B: Neural Distinguishers — تقرير (feasibility)

**التاريخ:** 30 نوفمبر 2026  
**السؤال:** هل توجد بنية تفاضلية (differential bias) في SHA-256d reduced-round لا تلتقطها linear/HD tradisional؟

---

## 1. المنهج

- **Input difference:** Δ ∈ {1, 128, 65536}
- **Output:** r-round SHA-256d digest (256 bits) for nonce pairs (n, n⊕Δ)
- **Task:** distinguish cipher output differences from random 256-bit strings
- **Models:** Logistic Regression (linear) + MLP(128,64)
- **Data:** 100,000 samples per (round, Δ), fixed header 733623

---

## 2. النتائج

| r | Δ | Logistic | MLP | n_pairs |
|---:|---:|---:|---:|---:|
| 4 | 1 | 1.0000 | 1.0000 | 100,000 |
| 4 | 128 | 1.0000 | 1.0000 | 100,000 |
| 4 | 65536 | 1.0000 | 1.0000 | 100,000 |
| 5 | 1 | 0.5899 | 0.6412 | 100,000 |
| 5 | 128 | 0.7362 | 0.8434 | 100,000 |
| 5 | 65536 | 0.5990 | 0.6852 | 100,000 |
| 6 | 1 | 0.5052 | 0.5723 | 100,000 |
| 6 | 128 | 0.5076 | 0.5750 | 100,000 |
| 6 | 65536 | 0.5047 | 0.5787 | 100,000 |
| 7 | 1 | 0.5045 | 0.5727 | 100,000 |
| 7 | 128 | 0.5066 | 0.5753 | 100,000 |
| 7 | 65536 | 0.5030 | 0.5750 | 100,000 |
| 8 | 1 | 0.4995 | 0.5746 | 100,000 |
| 8 | 128 | 0.5092 | 0.5747 | 100,000 |
| 8 | 65536 | 0.5060 | 0.5729 | 100,000 |

---

## 3. Interpretation

- **r=4:** perfect distinguisher (expected, weak rounds).
- **r=5:** strong bias (MLP 0.64–0.84).
- **r=6–8:** MLP accuracy ~0.572–0.579, CI above 0.5 → **detectable multi-bit bias**.
- **Logistic regression** drops to ~0.50 for r≥6 → bias is **nonlinear/multi-bit**, not captured by single-bit linear correlation (which died at r=6).

**Boundary update:**  
- Traditional linear max: r=5 (0.017).  
- Traditional differential HD: r=5 (shift +0.278/-0.418).  
- **Neural distinguisher:** r=8 (~0.575).

**Caveat:**  
- Fixed header only.  
- Reduced rounds only.  
- Not a 64-round break.  
- Need replication across headers and Δs.

---

## 4. Files

- `results/NEURAL_DISTINGUISH.csv`
- `results/NEURAL_DISTINGUISH.json`
- `src/35_neural_distinguish.py`