# FINAL_STATUS — دراسة انحياز nonce في البيتكوين

**التاريخ:** 29 نوفمبر 2026
**المجلد:** `/` (جذر المستودع)
**الحالة:** مغلقة كدراسة سلبية عند النطاق المختبر. ليست برهان استحالة.

---

## 1. الحجم

| المقياس | القيمة |
|---|---:|
| تعدادات القوالب الكاملة (2^32) | **1,643** |
| هاشات التعداد الكامل (1,643 × 2^32) | **7.056 تريليون** |
| هاشات مسح كثافة القوالب (9,037,056 × 2^20) | **9.476 تريليون** |
| إجمالي الهاشات (المجموع) | **~16.53 تريليون** |
| الرؤوس | 977,281 (2009–2026) |
| **عينة التحليل الفعلية** | **781,824 (2009 → 2023-03-21)** |
| الـholdout (غير مفتوح) | 195,457 رأسًا (781,824 → 977,280) |
| نسخ البيانات المتحقق منها | 3 (تطابق 100%) |
| تنقيات البيانات | 2 (`BIAS_CONTROL_V1` + `DATA_DEBIAS_V2_STAGE_BF`) |
| أنماط nonce | 2,062 |
| سجلات التجارب | 25 (`experiments.sqlite`) |

**تفصيل التعدادات:** 60 خام + 56 تنقية 1 + 15 تنقية 2 + 1,000 إغلاق + 500 تكرار 2010 + 8 بايت + 4 بت = **1,643**.
**تفصيل الهاشات:** 1,643 × 2³² = 7.056T (تعداد كامل) + 9,037,056 × 2²⁰ = 9.476T (مسح كثافة القوالب) = **16.53T**.

**نطاق البيانات:** كل تحليل في هذه الدراسة يقتصر على أول **781,824** رأسًا (حتى 2023-03-21). ملف الرؤوس الكامل يضم 977,281 رأسًا حتى 2026، لكن ما بعد 781,823 هو الـholdout ولم يُستخدم ولم يُفتح.

---

## 2. النتائج الحاسمة

| السؤال | النتيجة | الدليل |
|---|---|---|
| 100× قالب عند 32 بت؟ | **لا** | أقصى 4 مقابل 1 (Holm 1.0) |
| انحراف متوسط عند 24 بت؟ | **لا** | 255,580 / 256,000 = 0.9984 (p=0.406؛ بعد استبعاد nonce الكتلة الحتمي) |
| أثر حقبة 2010 عند 28 بت؟ | **لا** | 500 قالب: 1.013 (p=0.240) |
| مرشح 53749 (35 vs 16)؟ | **لم يتكرر** | 0 قوالب ≥30 في 500 |
| انحياز بت/بايت؟ | **لا** | bit p=0.995؛ low8 p=0.310 |
| تنبؤ nonce من الترويسة؟ | **لا** | AUC 0.4979–0.5012 |
| انتظام hash/target؟ | **نعم** | KS=0.00077؛ p=0.741 |
| ارتباط خطي مستقر عند 5–6؟ | **لا (عالميًا)** | أثر r=5 قالب-خاص: max ~0.0096، الزوج/الإشارة يتغيران |
| Backward SMT؟ | **cvc5: 22 عند 8 بت، 12 عند 12، 6 عند 16** | z3: 4 عند 16؛ 20+ timeout؛ توقيت SMT متغيّر |
| حد انتشار موحّد؟ | **4–6 جولات** | r=5 قالب-خاص (الزوج/الإشارة يتغيران)؛ r=6 عشوائي |
| زمن solver يتنبأ بالكثافة؟ | **غير حاسم** | 14/45 sat؛ ارتباط 32 بت لا يصمد (MWU p=0.804) |
| Neural distinguisher؟ | **r=4 perfect; r=5 0.64–0.84; r=6–8 ~0.57** | reduced-round only; not full-round break |
| Pool attribution؟ | **6.8% (time) / 31.4% (random)** | baseline 24.2% / 28.5%؛ 83 إشارة (z>2) عبر 29 مجمّعًا |
| تحليل متعدد التخصصات؟ | **لا edge** | H1–H6: CV 0.983، branching≈0، H_returns 0.49، ξ=0.122، p-adic 0.048، CF marginal |
| هل تركيب pool/year يفسّر البصمات؟ | **لا** | bit7 0.420→0.437 (كل CIs <0.5)؛ low8=0 0.0077→0.0059؛ ضوابط prev_hash = 0.500 |
| RNG ضعيف/reuse؟ | **لا** | 78 تكرارًا مقابل 71 متوقعًا |
| أفضلية شبكة؟ | **لا** | streakiness فقط |

**الأنماط المتكررة الوحيدة سلوكية:** `low8=0` (1.51×)، `small20` (310×)، nonce bit7 (42%)، version rolling (90.6% في 2023).

---

## 3. ما الذي كان سيغيّر النتيجة؟

1. **Distinguisher مستقر عند ≥6 جولات** (خطي/تفاضلي/جبري) مع تكرار مستقل.
2. **قالب واحد بكثافة 100× عند 32 بت** (لم يظهر في 1,643 تعدادًا).
3. **نموذج يتنبأ بالـ nonce بـAUC ≥0.55** على تقسيم زمني.
4. **دليل RNG reuse أو side-channel** من عتاد حقيقي.
5. **بيانات ASIC/شبكة/orphan** — غير متاحة.

---

## 4. الحدود

- الأهداف: 8–32 بت، وليس 80 بت (صعوبة الشبكة).
- 1,643 تعدادًا، وليست كل القوالب الممكنة.
- الأوزان تزيل تركيب pool/year فقط، وليس scan policy على مستوى الـnonce؛ التعداد الكامل هو الذي يزيل الأخير.
- لا ASIC/طاقة/shares؛ لا orphan/uncle.
- العينة المحجوبة (2023–2026) لم تُفتح.
- **H-D (ECDSA nonce bias) لم يُنفَّذ:** يحتاج بيانات توقيعات وتحليل lattice، وهو مشروع أمني منفصل؛ استرجاع مفاتيح محافظ حية خارج النطاق الأخلاقي لهذه الدراسة.
- **Lean 4 لم يُنفَّذ:** صياغة برهان scan-policy تحتاج أسابيع، وليست ضمن ميزانية الساعات.
- **BSV لم تُختبر:** الواجهات المجانية لم توفر رؤوسًا خفيفة؛ BCH فقط.
- **H-B مقطوع:** 31/45 قالبًا لم تُحل خلال 20s، والارتباط على 14 فقط.

---

## 5. الملفات الأساسية

| الملف | المحتوى |
|---|---|
| `REPORTS/PAPER_REVERSE_LEARNING.md` | الورقة العلمية الكاملة |
| `REPORTS/CLEAN2_REVERSE_LEARNING_REPORT.md` | تقرير التنقية الثانية |
| `REPORTS/FOUR_PATHS_REPORT.md` | المسارات الأربعة |
| `REPORTS/DIFFUSION_BOUNDARY_REPORT.md` | H-A: ANF/linear/differential/SMT |
| `REPORTS/SOLVER_DENSITY_BRIDGE.md` | H-B: زمن solver مقابل الكثافة |
| `REPORTS/CROSSCHAIN_BCH_REPORT.md` | H-C: تكرار BCH |
| `REPORTS/RH_PRIME_GAP_NOTE.md` | فرضية ريمان والأعداد الأولية |
| `REPORTS/NEURAL_DISTINGUISH_REPORT.md` | H-B: neural distinguishers |
| `REPORTS/COMPREHENSIVE_CLEANING_REPORT.md` | التنقية الشاملة وإعادة الاختبارات |
| `REPORTS/CROSSDISCIPLINARY_LIGHT_REPORT.md` | تحليل متعدد التخصصات + قرار المعدّن |
| `REPORTS/FORENSICS_REPORT.md` | بحث جنائي: بصمات المجمّعات + change-points |
| `REPORTS/GITHUB_COMPARISON_REPORT.md` | مقارنة مع دراسات GitHub |
| `DATA_MANIFEST.md` | SHA256 للملفات الأساسية |
| `run_all.ps1` | إعادة التشغيل |
| `requirements.txt` | الحزم |
| `results/experiments.sqlite` | 25 سجلًا |
| `results/EXACT_SWEEP_1000.csv` | 1,000 قالب × 2^32 |
| `results/EXACT_SWEEP_2010_500.csv` | 500 قالب 2010 |
| `results/EXACT_SWEEP_2010_COMPARISON.csv` | 67 / 500 / 567 |
| `results/LINEAR_HULL.csv` | مسح الأزواج 5–6 جولات |
| `results/BACKWARD_CVC5_FRONTIER.csv` | 8/12/16/20/24 بت × جولات |
| `results/DIFFUSION_BOUNDARY.csv` | H-A: r=1..8 |
| `results/DIFFUSION_REPLICATION.csv` | H-A: تكرار N=2^19 |
| `results/SOLVER_DENSITY.csv` | H-B: 45 قالبًا |
| `results/BCH_HEADERS.csv` | 300 رأس BCH |
| `results/HEADER_BIAS_EXACT.csv` | H-D: 200 قالب (corrected) |
| `results/HEADER_BIAS_EXACT_WRONGTAIL.csv` | H-D: نسخة خاطئة (توثيق) |
| `results/CAUSAL_CLEANING_V2.csv` | تقديرات IPW/EB/GREG/TMLE + bootstrap |
| `results/NEGATIVE_CONTROLS.csv` | ضوابط prev_hash وbit0 |
| `results/E_VALUES.csv` | حساسية الالتباس الخفي |
| `results/CBPS_VERSION_ROLLING.csv` | CBPS + فحص overlap |
| `results/CAUSAL_DISCOVERY.csv` | PC-skeleton |
| `results/LOWBYTE_RETEST.csv` | إعادة اختبار البايت المنخفض |
| `results/CROSS_DAILY.csv` | تجميعات يومية (block arrivals) |
| `results/CROSS_SEISMO_FRACTIONAL.json` | نتائج H1–H6 |
| `results/CROSS_MFDFA.csv` | MF-DFA spectrum |
| `results/CROSS_PADIC.csv` | p-adic clustering |
| `results/MINER_DECISION.json` | قرار المعدّن (solo vs pool) |
| `results/FORENSICS_SUMMARY.json` | Forensics: attribution + change-points |
| `results/FORENSICS_STABILITY.csv` | استقرار بصمات المجمّعات |
| `results/FORENSICS_CHANGEPOINTS.csv` | 83 إشارة (z>2) عبر 29 مجمّعًا — مرشحة، وليست مؤكدة |
| `results/ADV_FORENSICS_CHANGEPOINTS.csv` | ruptures (consensus 0، z-score 83) |
| `results/ADV_FORENSICS_WAVELET.csv` | 8 anomalies (pywt) |
| `results/ADV_FORENSICS_CLUSTERS.csv` | 4 clusters (KMeans) |
| `results/ADV_FORENSICS_SUMMARY.json` | ملخص متقدم |

---

## 6. الخلاصة

**لا يوجد دليل على انحياز تشفيري قابل للاستغلال في SHA-256d عند النطاق المختبر.**

- 16.53 تريليون هاش.
- 1,643 تعدادًا.
- تنقيتان، 2,062 نمطًا، 4 مسارات.
- لا 100×، لا ارتباط خطي مستقر، لا تنبؤ، لا RNG ضعيف، لا أثر 2010.
- حد الانتشار 4–6 (r=5 قالب-خاص)؛ cvc5 22 عند 8 بت، 12 عند 12، 6 عند 16 (توقيت متغيّر).
- BCH يكرر البصمات السلوكية؛ H-B غير حاسم.
- H-D/Lean/BSV مؤجلة أو خارج النطاق، وليست نتائج سلبية.

**النتيجة السلبية قوية، لكنها ليست برهان استحالة.** المسارات المتبقية تحتاج عتادًا/بيانات جديدة، لا مزيدًا من نفس الاختبارات.
