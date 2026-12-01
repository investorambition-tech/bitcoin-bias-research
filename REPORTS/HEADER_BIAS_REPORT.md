# H-D: Header Bias — تقرير (مصحح)

**التاريخ:** 30 نوفمبر 2026  
**السؤال:** هل يمكن لحقول الرأس (prevhash/merkle/timestamp/version) أن تخلق رأسًا «ضعيفًا» (أقل محاولات)؟

---

## 1. المنهج

- **Phase 1:** 1,000 رأس صناعي (N=2¹⁶) screened by:
  - linear max (r=5)
  - differential HD shift (r=5)
- **Phase 2:** cvc5 (r=6, 16-bit, 60s) for top 100.
- **Phase 3 (corrected):** exact 2³² for:
  - 50 weakest
  - 50 strongest
  - 100 real headers

**تصحيح مهم:** exact sweep original counted the **wrong tail** (raw state last word).  
Corrected to **first-word threshold** (mining target).  
Old results preserved in `HEADER_BIAS_EXACT_WRONGTAIL.csv`.

---

## 2. النتائج (24-bit)

| Group | n | mean hits₂₄ | std | min | max |
|---|---:|---:|---:|---:|---:|
| weak | 50 | 255.58 | 14.54 | 216 | 286 |
| strong | 50 | 255.76 | 16.31 | 220 | 292 |
| real | 100 | 257.97 | 16.55 | 219 | 306 |

- **Weak vs Strong:** t = -0.058, p = 0.954
- **Weak vs Real:** t = -0.905, p = 0.367
- **Strong vs Real:** no significant difference.

**النتيجة:** لا فرق. Reduced-round weakness (linear/diff/cvc5) **لا يتنبأ** بكثافة 24-bit.

---

## 3. النتائج (32-bit wins, ≥2)

| Group | n | wins (≥2) | rate |
|---|---:|---:|---:|
| weak | 50 | 12 | 0.24 |
| strong | 50 | 15 | 0.30 |
| real | 100 | 24 | 0.24 |

- Expected under Poisson(1): ~0.264.
- **No advantage for weak headers.**

---

## 4. Interpretation

- **Header bias (at tested scale):** negative.
- Reduced-round metrics (linear max, diff shift, cvc5 time) **do not** identify full-round weak headers.
- Real headers behave like random synthetic headers at 24/32 bits.
- **No shortcut found.**

---

## 5. Files

- `results/HEADER_BIAS_SCREEN.csv`
- `results/HEADER_BIAS_CVC5.csv`
- `results/HEADER_BIAS_EXACT.csv` (corrected)
- `results/HEADER_BIAS_EXACT_WRONGTAIL.csv` (old, for audit)
- `src/33_header_bias.py`