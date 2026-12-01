# بحث جنائي: بصمات المجمّعات (Forensics) — تقرير

**التاريخ:** 30 نوفمبر 2026  
**النطاق:** 781,824 كتلة (2009–2023)، 138 مجمّعًا

---

## 0) الخلاصة

- **بصمات المجمّعات (population-level) مستقرة**: bit7 CV ≈ 0.06 لـ bitfury (69 شهرًا).
- **التصنيف على مستوى الكتلة (per-block) ضعيف**: 31.4% vs 28.5% baseline (lift 1.10×) في split عشوائي؛ **6.8% vs 24.2%** في split زمني (فشل).
- **83 نقطة تغيير (change-points)** عبر 29 مجمّعًا → متسق مع تغييرات firmware/سياسة (ارتباط، لا إثبات سببي).
- **الفرصة البحثية:** change-point detection + population fingerprinting، وليس per-block attribution.

---

## 1) المنهج

**الهدف:** هل يمكن تحديد المجمّع من بصمات الـnonce (bit7، low8، version rolling، popcount، etc.)؟

**البيانات:** 781,824 كتلة، 15 مجمّعًا + "other".

**النموذج:** HistGradientBoostingClassifier (200 trees، max_leaf=31).

**السمات:** bit7, low8_zero, low8_lt8, version_rolling, nonce_popcount, nonce_trailing_zeros, nonce_lower_half, nonce_small_20, hour, dow, ts_mod_60.

---

## 2) النتائج

### 2.1 Per-block attribution (time split: train < 2022, test ≥ 2022)

| المقياس | القيمة |
|---|---:|
| Baseline (majority) | 24.2% |
| Model accuracy | **6.8%** (lift 0.28×) |
| Macro F1 | 0.018 |

**فشل.** التوزيعات تغيرت (firmware changes، new pools).

### 2.2 Per-block attribution (random split 80/20)

| المقياس | القيمة |
|---|---:|
| Baseline | 28.5% |
| Model accuracy | **31.4%** (lift 1.10×) |

**ضعيف ولكن non-zero.** البصمات موجودة لكنها ضعيفة على مستوى الكتلة.

### 2.3 Importance (permutation)

| Feature | Importance |
|---|---:|
| version_rolling | 0.0020 |
| nonce_lower_half | 0.00016 |
| nonce_trailing_zeros | 0.000096 |
| bit7 | 0.000012 |

version_rolling هو **السمة الأقوى** (لكن ضعيفة).

### 2.4 Stability (population-level)

| Pool | bit7 mean | bit7 CV | n_months |
|---|---:|---:|---:|
| bitfury | 0.499 | 0.064 | 69 |
| huobipool | 0.475 | 0.071 | 38 |
| asicminer | 0.499 | 0.060 | 7 |

**CV ≈ 0.06** → بصمات مستقرة (population-level).

### 2.5 Change-points (83 عبر 29 مجمّعًا)

- 83 نقطة تغيير (|z| > 2) في bit7 (30-day rolling mean).
- 29 مجمّعًا affected.
- **هذا هو الإشارة (signal):** كشف تغييرات firmware/سياسة.

---

### 2.6 Advanced forensics (ruptures + pywt wavelets + clustering)

**ruptures (PELT/Binseg/BottomUp):** 0 consensus change-points (methods don't agree with pen=10). The z-score method (|z|>2) is more sensitive (83 CPs).

**pywt wavelet anomalies (8 across 7 pools):**

| Pool | Month | Detail coef | Threshold |
|---|---|---:|---:|
| antpool | 2014-08 | -0.1115 | 0.0841 |
| antpool | 2014-10 | -0.0936 | 0.0841 |
| bitclub | 2015-11 | -0.1507 | 0.1493 |
| cloverpool | 2022-09 | 0.0647 | 0.0592 |
| eligius | 2012-02 | -0.1897 | 0.1552 |
| f2pool | 2013-12 | -0.0973 | 0.0759 |
| huobipool | 2021-11 | 0.1661 | 0.1660 |
| viabtc | 2020-06 | 0.0898 | 0.0818 |

**Time-series clustering (KMeans, 4 clusters):**

| Cluster | Pools | Character |
|---|---:|---|
| 0 | 41 | Mainstream (antpool, f2pool, viabtc, ...) |
| 1 | 3 | Newer pools (terrapool, pegapool, marapool) |
| 2 | 28 | Older/smaller (bitfury, asicminer, bitclub, ...) |
| 3 | 5 | Recent (foundryusa, luxor, tangpool, ...) |

**Interpretation:** Clusters reflect **era** (when the pool was active), not scan policy. Wavelet anomalies detect **abrupt fingerprint shifts** (firmware changes).

## 3) التفسير

1. **Population fingerprints مستقرة** — pools have distinct average nonce patterns.
2. **Per-block attribution ضعيف** — 1.10× lift، not useful for attribution.
3. **Change-points قابلة للكشف** — 83 across 29 pools → **network health monitoring**.
4. **version_rolling هي السمة الأقوى** — pools differ in version rolling adoption.

---

## 4) "الضوء" (The Light)

### 4.1 Change-point detection (الفرصة 1)

**83 change-points across 29 pools** — candidate forensic signal (consistent with, not proof of):
- Consistent with firmware updates (e.g., bitfury's bit7 shift).
- Consistent with pool mergers/acquisitions (e.g., btcguild → antpool).
- Consistent with scan-policy changes (e.g., version rolling adoption).

**Publication angle:** "Detecting miner firmware changes via nonce fingerprints."

### 4.2 Population fingerprinting (الفرصة 2)

- Pools have **stable, distinct** average fingerprints (CV ~0.06).
- This enables **pool share estimation** from nonce patterns alone (when pool labels are missing).
- Useful for **historical attribution** (e.g., identifying Satoshi's blocks).

### 4.3 Network health monitoring (الفرصة 3)

- Monitor nonce entropy, bit7, low8=0 over time.
- Alert on sudden shifts (potential attacks, firmware bugs, pool takeovers).
- **Actionable** for pool operators and researchers.

---

## 5) ما لا يمكن (الحدود)

- **Per-block attribution:** 1.10× lift، not useful.
- **Real-time attribution:** requires pool labels (not available for unknown blocks).
- **Causal claims:** fingerprints are behavioral, not hash bias.

---

## 6) الحكم

\[
\boxed{\text{Population fingerprints مستقرة؛ Per-block attribution ضعيف؛ Change-points قابلة للكشف.}}
\]

**"الضوء" = Change-point detection + Population fingerprinting + Network health monitoring.**

**الفرصة البحثية (publishable):**
1. **"Detecting miner firmware changes via nonce fingerprints"** — change-point paper.
2. **"Pool attribution from aggregate nonce patterns"** — historical attribution.
3. **"Network health monitoring via nonce entropy"** — real-time monitoring.

---

**الملفات:**
```
results/FORENSICS_SUMMARY.json
results/FORENSICS_POOL_REPORT.csv
results/FORENSICS_FEATURE_IMPORTANCE.csv
results/FORENSICS_STABILITY.csv
results/FORENSICS_CHANGEPOINTS.csv
src/40_forensics.py
```