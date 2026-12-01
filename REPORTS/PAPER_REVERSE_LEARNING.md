# هل يخفي SHA-256d أنماطًا قابلة للاستغلال؟
## دراسة تعداد كامل وتنقية مزدوجة

**Do Bitcoin Nonce Biases Exist? Evidence from 1,643 Exhaustive 2³² Sweeps and Twice-Cleaned Data**

**29 نوفمبر 2026**

---

## Abstract (English)

Bitcoin miners search a 32-bit nonce space for a double-SHA-256 digest below a target. Claims of nonce "density" or "bias" often conflate the miner's scan order with the hash function. We separate the two using exhaustive enumeration: for 1,643 template runs (60 raw, 56 first-cleaned, 15 twice-cleaned, 1,000 closure, 500 2010 replication, 8 byte-class, 4 bit-class), we compute all 2³² nonces and subtract the known real block nonce. We also use the project's twice-cleaned frame (`DATA_DEBIAS_V2_STAGE_BF`, 781,824 blocks, cross-fitted cap-8 weights) and a pre-registered pattern scan, ML, temporal, pool, round-contribution, and rule-search analysis. We find no 100× template density: no template exceeded 6 wins in the 1,000-template closure at 32 bits (twice-cleaned max 2; first-clean max 4); Holm p=1.0, and the largest 28-bit deviation is 1.63× (Holm p=0.197; first-clean 1.69×, Holm 0.418). An expanded 1,000-template closure at 24 bits gives lift 0.9984 (p=0.406), ruling out a ~1% average deviation; one 28-bit candidate (35 vs 16, conditional p=2.15e-7) was not replicated in 500 additional 2010 templates (28-bit lift 1.013, p=0.240; combined 567 templates 1.018, p=0.091) and is reported as a single-template outlier, not a discovery. Byte- and bit-level densities are uniform (low-byte p=0.310, bit p=0.995). Hash/target ratios are uniform (KS p=0.741). ML cannot predict nonce properties (AUC 0.4979–0.5012). The only recurring patterns are behavioral: nonce bit 7 (42.0%), BIP320 version rolling (0% before 2016, 90.6% in 2023), `low8=0` (1.51×), and `nonce<2²⁰` (310×). A multi-bit linear-hull scan finds no stable 5-round correlation (0.0172 at N=2¹⁸ falls to 0.0076 at N=2¹⁹ and does not replicate across headers); only the 4-round shortcut is exact. cvc5 solves up to 22 rounds at 8-bit, 12 at 12-bit, 6 at 16-bit (solver time varies: 5 flips sat/timeout), and 4 at 20-bit, while z3 stops at 4; 24-bit and 64-round targets remain out of reach. Round-contribution analysis shows no target information before round 64; a 1,792-rule search finds a nominal 3.98× rule that does not survive Bonferroni correction (p=1.0). We conclude that apparent nonce biases in Bitcoin are scan-policy/device artifacts, not a detectable SHA-256d bias at the tested scale. Full 64-round SHA-256 remains unbroken; a 100× probabilistic advantage is unsupported. A 300-header BCH sample (2017–2023) reproduces the same behavioral nonce fingerprints as Bitcoin (bit 7, low8<8, BIP320 version rolling), consistent with a scan-policy/hardware origin. ANF, linear, differential and SMT views place the diffusion boundary at 4–6 rounds: the 5-round effect is real per template but its best linear pair and differential sign change between headers, so it is not a universal distinguisher. Solver solve time at 5 rounds does not robustly predict 24/28/32-bit template density (14/45 solved; censored, no consistent association). A comprehensive reweighting of the observed frame (IPW, entropy balancing, GREG, TMLE, CBPS, negative controls, E-values, PC-skeleton) shows that pool/year composition does not explain the nonce fingerprints: bit7 stays at 0.437 (95% CI below 0.5), low8=0 at 0.0059 (null 0.0039), while clean negative controls (previous-block hash bits) remain 0.500; exact enumeration remains the only way to remove scan order.

---

## 1. المقدمة

التعدين في البيتكوين هو بحث عن nonce بحيث يكون `SHA256(SHA256(header)) < target`. الـ nonce 32 بت فقط، لكن المعدّن يغيّر أيضًا extranonce، والطابع الزمني، وجذر Merkle. السؤال الذي يطرحه هذا المشروع: **هل توجد بنية في SHA-256d تجعل بعض الـ nonces أو القوالب أكثر احتمالًا للنجاح؟**

الادعاءات السابقة في المشروع وجدت "density gain" تاريخيًا (2.41× تدريب، 1.45× تحقق)، لكنها كانت غير مستقرة، وفسّرها المشروع لاحقًا كأثر **scan policy**. المشكلة المنهجية:

```
P(nonce) = P(المعدّن يجرّب nonce) × P(الهاش ينجح | nonce)
```

أي قياس لتوزيع الـ nonces الفائزة يقيس **الخليط**، لا العامل الثاني. لفصل العاملين، نستخدم **التعداد الكامل** لكل الـ 2^32 nonce: كل nonce يُجرّب، فلا يوجد ترتيب مسح.

**المساهمات:**

1. **1,643 تعدادًا كاملًا** (143 أساسية + 1,000 إغلاق + 500 تكرار) لعينات من الرؤوس الحقيقية.
2. **تنقيتان للبيانات** (`BIAS_CONTROL_V1` ثم `DATA_DEBIAS_V2_STAGE_BF`، cap=8، cross-fitted).
3. **فصل صريح** بين scan policy وكثافة الهاش.
4. **إغلاق فجوتين** كانتا مفتوحتين: round contribution وrule search.
5. **نتيجة سلبية موثقة** مع سجل تجارب `experiments.sqlite`.

---

## 2. الأعمال ذات الصلة

### 2.1 `bmrl` — Bitcoin Mining Research Lab (2026)

مستودع GitHub (3.1MB، 213 ملفًا، 67 سجل تجربة) يسأل: "هل يمكن تعدين البيتكوين بعدد هاشات أقل؟" وجد:

- 977,066 رأسًا، `hash/target` موحّد (KS p=0.87).
- 16 قالبًا × 2^32: لا استراتيجية تتفوق على البحث الشامل.
- 60,000 قاعدة/جولة: من 5 جولات لا قاعدة تتفوق على العشوائية؛ عند 64 جولة ضمن 1%.
- البنية تنتهي عند الجولة 5 من 128.
- بصمات: nonce bit 7، version rolling 95.9% في 2026.
- Grover: 14,977 qubit، 82,496 Toffoli؛ الأخطاء تمنع الفائدة العملية.

**الفرق:** `bmrl` يركز على البنية الجولاتية والهندسة؛ نحن نركز على **تنقية confounders** و**تعداد أوسع** و**فصل scan policy**.

### 2.2 قياس السباحين

Canhui Wang et al. (IEEE BIGCOM 2020) قدموا قياسًا وتحليلًا لسباحين البيتكوين. نحن نستخدم سجل السباحين (`pool_ledger_v2`) لكننا لا ندّعي قياس شبكة حيًّا.

### 2.3 تحليل SHA-256

- Nyberg & Knudsen (1994): حد تفاضلي `2^{3-n}` بشرط استقلال مفاتيح الجولات.
- Nyberg (2019): تحليل خطي أفيني، استبعاد نصف التقريبات غير المفيدة.
- أفضل هجمات SHA-256 الكامل: لا شيء على 64 جولة؛ تصادمات على 39 خطوة (2026) بتعقيد ≥2^104، preimages على 47 جولة بتعقيد 2^255.6.
- التعدين يحتاج **partial preimage**، وليس collision.

### 2.4 تحسينات التعدين

- Midstate: توفير ~33% (قياسي في كل ASIC).
- AsicBoost: ~20% (Hanke 2016)، قياسي.
- BIP320 version rolling: مساحة بحث إضافية، ليس كسرًا.

---

## 3. البيانات

| المصدر | المحتوى | التحقق |
|---|---|---|
| `headers_verified.parquet` | 977,281 رأسًا (2009–2026) | 3 نسخ مستقلة، تطابق 100% |
| `pool_ledger_v2` | 2009–2023، pool/ambiguous | 15 ملفًا، 781,824 صفًا |
| `BIAS_CONTROL_V1` | 749,334 صفًا، `BiasWeight` | تنقية 1، 2009 مستبعد |
| `DATA_DEBIAS_V2_STAGE_BF` | 781,824 صفًا، `CleanWeight` cap=8 | تنقية 2، cross-fitted |

**التقسيم:**

- Discovery: 2009 – منتصف 2019.
- Validation: منتصف 2019 – 2023.
- Holdout: 2023–2026 — **لم تُفتح**.

**التنقية الثانية** توازن `core6` (البتات 6,7,28,29,30,31) داخل (سباح × سنة × إصدار × صعوبة)، بأوزان cross-fitted ومقصّصة عند 8. ESS = 524,787.

---

## 4. المنهج

### 4.1 التعداد الكامل

لكل رأس:

1. بناء الكتل الثلاث: 64 بايت الأولى، 16 بايت الأخيرة + padding، ثم digest + padding.
2. تعداد كل 2^32 nonce.
3. عدّ الهاشات تحت 8، 12، 16، 20، 24، 28، 32 بت.
4. **طرح الـ nonce الحقيقي** (لأنه فائز عند كل العتبات) قبل مقارنة `Poisson(2^{32-b})`.
5. Holm داخل كل عتبة.

### 4.2 كثافة البايتات والبتات

- 8 رؤوس، كل 2^32 nonce، عند 16 و20 بت.
- 256 فئة low8 و256 high8؛ chi-square.
- 4 رؤوس، كل 2^32، عند 16 بت: 32 بت + mod16.

### 4.3 مسح الأنماط

- 2,062 مرشحًا: mod 2..1000، 32 بت، 512 بايت، 11 نطاقًا.
- أوزان `CleanWeight`، تحقق زمني، Holm، تكرار ≥4 سنوات، رفع ≥1.2×.

### 4.4 التعلّم الآلي

- HistGradientBoosting، 80 تكرارًا.
- Train 586,368 (2009–2019)، Test 195,456 (2019–2023).
- `sample_weight=CleanWeight`.
- AUC/balanced accuracy مقابل الأغلبية.

### 4.5 الزمني والسباحون

- 669,377 بلوكًا (2011–2022)، توقع حسب أيام التقويم.
- بصمات سباحين بأوزان التنقية الثانية.

### 4.6 Round contribution

- 3 رؤوس × 2^20 nonce.
- SHA256d مخفض إلى r جولة في كل الضغطات، r ∈ {1..64}.
- مقياس: AUC لـ `score_r` في التنبؤ بهدف 64 جولة، وcapture@1%/5%.
- `distinct_scores` لقياس متى يدخل الـ nonce.

### 4.7 Rule search

- 1,792 قاعدة: 1,200 تقاطع بتات عشوائي (1–3 literals)، 256 low8، 256 high8، 16 mod16، 64 mod64.
- Train: 2013، 2018. Test: 2016، 2021.
- 2^18 nonce/قالب، هدف 10 بت.
- اختيار أفضل 30 قاعدة تدريبًا، اختبار على قوالب غير مرئية.
- Permutation null (100 تكرار) + Bonferroni.

### 4.8 التسجيل المسبق

- الفرضيات ومعايير النجاح سُجلت في `PREREGISTRATION.md` قبل التحليل.
- العينة المحجوبة لم تُفتح.

---

## 5. النتائج

### 5.1 المسح الساذج: 253 → 34 → 41

| النمط | خام | تنقية 1 | تنقية 2 |
|---|---:|---:|---:|
| `low8<8` | 1.65× | 1.26× | 1.25× |
| `low8=0` | 1.98× | 1.53× | 1.51× |
| `small_20` | 933× | 317× | 310× |
| `high8 48/49` | 0.97× | 1.30× | 1.30× |
| عدد الأنماط | 253 | 34 | 41 |

**ملاحظة:** التنقية الثانية أزالت بصمات السباحين القوية، لكنها **ضخّمت** `high8 48/49` (كان 0.97× خامًا). الأوزان الوصفية ليست سببية؛ قد تخلق أنماطًا.

### 5.2 كثافة القوالب الكاملة

**131 قالبًا حقيقيًا** (60 خام + 56 تنقية 1 + 15 تنقية 2) × 2^32.

**5.2.1 إغلاق 1,000 قالب عند 24 بت (تنقية ثانية):**

| العتبة | المتوقع/قالب | الإجمالي المصحح | المتوقع الكلي | الرفع | z | p | أقصى قالب |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 بت | 256 | 255,580 | 256,000 | **0.9984** | −0.83 | 0.406 | 307 (1.20×) |
| 28 بت | 16 | 16,073 | 16,000 | 1.0046 | +0.58 | 0.564 | **35 (2.19×)** |
| 32 بت | 1 | 963 | 1,000 | 0.963 | −1.17 | 0.242 | 6 (6×) |

- **لا انحراف متوسط عند 24 بت** (0.9984، p=0.406). 1,000 قالب تكفي لكشف ~1% (5σ). فاصل الثقة 95% للرفع: **−0.55% إلى +0.22%** (Poisson؛ مع overdispersion 1.017: +0.23%) (مرصود −0.164%).
- **اصطلاح العدّ:** «الإجمالي المصحح» = الإصابات ناقص nonce الكتلة الحقيقي (إصابة حتمية عند كل العتبات). ملف `EXACT_SWEEP_1000.csv` يسجّل `hits_*` **شاملة** هذا الـnonce (لذا مجموعه 256,580 عند 24 بت). استبعاده من البسط والمتوقع معًا يترك الرفع كما هو (255,580 / 256,000).
- أقصى 24 بت = 307 مقابل 256 (1.20×) — هذا هو **الحد الأقصى المتوقع** لـ1,000 عينة Poisson(256)، وليس دالًا بعد التصحيح.
- **مرشح واحد عند 28 بت:** height=53749 (2010)، 35 مقابل 16 (2.19×)، p شرطي (28|24) = 2.15e-7، p مشترك (28|24 + 32|28) = 6.73e-7. محاكاة العدم (300 تكرار) تعطي حدًا أدنى للمشترك ~4.65e-6، أي أن المرشح تحت العتبة.
- **لكن:** عدّه عند 24 بت = 215 (أقل من 256)، أي أنه **انحراف شكل/تركيز** وليس كثافة موحدة. وعلى مستوى سنة 2010، الزيادة عند 28 بت هي z=1.71 فقط (غير دالة بعد 15 سنة). وهو **قالب واحد**، وليس نمطًا متكررًا 4 مرات/سنة.
- **الحكم:** مرشح إحصائي يستحق تكرارًا مستقلًا، وليس اكتشافًا. لا 100×، ولا يغيّر النتيجة السلبية.

**5.2.2 تكرار 2010 (500 قالب جديد، مستقل):**

| المجموعة | القوالب | 28 بت المصحح | المتوقع | الرفع | z | p |
|---|---:|---:|---:|---:|---:|---:|
| 2010 الأصلي | 67 | 1,128 | 1,072 | 1.052 | 1.71 | 0.087 |
| تكرار 2010 | 500 | 8,105 | 8,000 | **1.013** | 1.17 | **0.240** |
| 2010 المدمج | 567 | 9,233 | 9,072 | 1.018 | 1.69 | 0.091 |

- التكرار **لم يؤكد** زيادة 28 بت: 1.013 فقط (p=0.24).
- عدد القوالب ذات `c28 ≥ 30`: الأصلي 2، التكرار **0**.
- `c28 ≥ 35`: الأصلي 1 (height 53749)، التكرار **0**.
- أعلى مرشح في التكرار: 29 مقابل 16 (p=0.0029)، وبعد 500 اختبار غير دال.
- **النتيجة:** لا أثر لحقبة 2010؛ height 53749 يبقى **شذوذًا فرديًا**، وليس نمطًا متكررًا.

| العتبة | المتوقع/قالب | أفضل انحراف | Holm |
|---:|---:|---:|---:|
| 32 بت | 1 | 2.0× | 1.0 |
| 28 بت | 16 | 1.63× | 0.197 |
| 24 بت | 256 | 1.09× | 1.0 |
| 20 بت | 4,096 | 1.03× | 0.66 |

**لا 100×.** لو وُجد، لرأينا ~100 فوز عند 32 بت؛ أقصى ما رأيناه 5 (منها الـ nonce الحقيقي).

**ملاحظة:** أرقام الجدول للتنقية الثانية (15 قالبًا). التنقية الأولى (56 قالبًا) أعطت: 32 بت = 4 مقابل 1 (Holm 1.0)، 28 بت = 1.69× (Holm 0.418)، 24 بت = 1.15× (Holm 0.60).

### 5.3 كثافة البايتات والبتات

| الفئة | n | chi² | p | أقصى رفع |
|---|---:|---:|---:|---:|
| low8 @16 | 8 | 265.66 | 0.310 | 1.059 |
| high8 @16 | 8 | 251.75 | 0.546 | 1.058 |
| low8 @20 | 8 | 235.29 | 0.807 | 1.344 |
| high8 @20 | 8 | 247.07 | 0.627 | 1.313 |
| 32 بت @16 | 4 | 14.44 | **0.995** | 1.004 |
| mod16 @16 | 4 | 15.48 | 0.417 | 1.010 |

**التوزيع موحّد.** لا بت واحد ينحرف بأكثر من 0.4%.

### 5.4 انتظام `hash/target`

- n = 781,824.
- mean = 0.500127، median = 0.500152.
- KS = 0.000771، **p = 0.741**.

يطابق `bmrl` (KS p=0.87). لا معدّن يجد بلوكات "أسهل" من العشوائية.

### 5.5 بصمات المعدّنين

| السنة | nonce bit7 | version rolling (BIP320) |
|---|---:|---:|
| 2009 | 19.6% | 0.0% |
| 2013 | 44.9% | 0.0% |
| 2016 | 42.9% | 3.3% |
| 2019 | 46.5% | 44.1% |
| 2021 | 41.0% | 73.2% |
| 2023 | 23.3% | **90.6%** |

- nonce bit7 منحاز بقوة (42.0% overall، p≈0) — بصمة سلوكية.
- version rolling يتبع منحنى تبني واضحًا.
- **ليست انحياز هاش:** التعداد الكامل (5.3) يثبت uniformity.

### 5.6 التعلّم الآلي

| الهدف | AUC | دقة متوازنة | الأغلبية |
|---|---:|---:|---:|
| nonce < 2^31 | 0.4979 | 0.4997 | 0.4938 |
| low8 < 128 | 0.4995 | 0.4996 | 0.4901 |
| high8 < 128 | 0.4979 | 0.4997 | 0.4938 |
| low8 < 16 | 0.5012 | 0.5000 | 0.9387 |
| mod16 | — | 0.0721 | 0.0781 |
| pool | — | 0.2175 | 0.2548 |

**لا تنبؤ.** AUC ≈ 0.50.

### 5.7 الزمني

669,377 بلوكًا (2011–2022):

- فبراير +3.0% (p=1.2e-12).
- نوفمبر −3.9% (p=2.4e-21).
- الربع الرابع −2.3% (p=7.2e-28).

تأثيرات 1–4%، والأرجح بيئية (موسم الطاقة/تعديل الصعوبة)، وليست 4 دورات/سنة.

### 5.8 Round contribution

| r | AUC | capture@1% | distinct scores |
|---:|---:|---:|---:|
| 1–3 | 0.500 | 0.8% | 1 |
| 4 | 0.493 | 0.7% | many |
| 5 | 0.506 | 1.7% | many |
| 8 | 0.489 | 0.9% | many |
| 12 | 0.490 | 0.9% | many |
| 24 | 0.498 | 1.0% | many |
| 48 | 0.521 | 0.5% | many |
| 64 | 1.000 | 100% | full |

**القراءة:**

- الـ nonce لا يؤثر قبل الجولة 4 (score ثابت).
- من الجولة 4 إلى 63، الهاش المخفض **لا يحمل معلومة** عن هدف 64 جولة (AUC ≈ 0.5).
- لا يوجد "shortcut" من تقليص الجولات.

### 5.9 Rule search

- أفضل قاعدة اختبار: `low8_165`، رفع 3.98×، p=0.0011، permutation p=0.01.
- لكن: 1,792 قاعدة × 256 قيمة low8 → Bonferroni = 1.0.
- 8 إصابات فقط في 2,048 مختارة؛ توقّع 2.
- **ليست اكتشافًا.** تتسق مع بصمة عدّاد العتاد.

### 5.10 المسارات الأربعة (تنفيذ كامل)

بعد إغلاق الفجوتين، نُفِّذت المسارات الأربعة المفتوحة:

#### أ) التحليل الخطي/الأفيني

3 رؤوس × 2^18 nonce، 32 بت إدخال × 256 بت إخراج:

| r | max \|corr\| | p (Bonferroni) |
|---:|---:|---:|
| 4 | **1.0000** | 0 |
| 5 | 0.0172 (رأس واحد) | 2.9e-13 |
| 6 | 0.0078 | 1.0 |
| 8 | 0.0086 | 0.96 |
| 16 | 0.0084 | 1.0 |
| 64 | 0.0084 | 1.0 |

- r=4: علاقة خطية تامة (4-round shortcut).
- r=5: 0.0172 عند N=2^18، لكن عند N=2^19 **الزوج نفسه (16→97) انخفض إلى 0.0076**. المسح الكامل يعطي max ~0.0096 في رأسين، ويصمد بعد Bonferroni، لكن الزوج الأمثل (9→96 مقابل 2→96) والإشارة يختلفان — **بنية قالب-خاص**، وليست عالمية (تفاصيل H-A في 5.10هـ).
- **مسح الأزواج (496 زوجًا × 256 بت):** أقصى ارتباط 0.0107 (13,14→96) عند N=2^19، لكن 8 رؤوس مستقلة أعطت معاملات **−0.0032 إلى +0.0085** بإشارات غير متسقة؛ لا أثر مستقر.
- r=6: أقصى زوج 0.0058–0.0064، ولا يصمد بعد تصحيح 8,192 زوجًا (p=1.0).
- **الاستنتاج:** لا ارتباط عالمي مستقر عند 5–6؛ توجد بنية r=5 قالب-خاصة فقط. العلاقة العالمية المؤكدة الوحيدة عند **r=4**.

#### ب) Backward Propagation (z3/cvc5)

**حد SMT (cvc5، 60s، رأس 446033، ضمن الشبكة المختبرة):**

| هدف (بت) | أعلى نقطة محلولة | الوقت |
|---:|---:|---:|
| 8 | **22** | 33.5s (20: 59.1s؛ 24 timeout) |
| 12 | **12** | 48.4s (11: 58.7s؛ 13 لم يُختبر) |
| 16 | **6** | 56.0s ثم 16.3s (5: sat 4.7s ثم timeout) |
| 20 | 4 | 23.6s (5 timeout) |
| 24 | 4 | timeout |

- z3: 4 جولات عند 16 بت.
- cvc5 (بروتوكول V2 موحّد، رأس 446033، 60s لكل نقطة): 22 عند 8 بت، 12 عند 12، 6 عند 16، 4 عند 20؛ 24 timeout.
- **التوقيت غير مستقر:** نفس النقطة (5,16) أعطت sat في 4.7s وtimeout في تشغيل آخر؛ (6,16) sat في 56s و16.3s. الحالة تعتمد على heuristics.
- **لكن:** هدف 8 بت يعني ~256 هاش بالتعداد العادي؛ SMT أبطأ بكثير من brute force. القيمة **نظرية** (حد البنية)، وليست فلترًا عمليًا.
- الأزمنة تختلف مع heuristics/learned clauses؛ المهم هو النقاط المحلولة، وليس الزمن الدقيق.

#### ج) التنفيذ/RNG

- 78 nonce مكرر مقابل 71 متوقعًا (فرق ضجيج).
- 0 تكرار داخل pool/year؛ 0 تسلسل ±1؛ 0 nonce=0/max.
- 14,506 طابعًا للخلف، 318 مكررًا — متسق مع median-time-past.
- **لا RNG ضعيف.** Side channel يحتاج مختبر ASIC.

#### د) الشبكة/الاستراتيجية

- same-pool pairs: 80,059 مقابل 72,330 متوقعًا (z يصل 25.8).
- فترات السباحين ترفض التوزيع الأسي العام (KS p تصل 2.9e-107).
- version rolling 90.8% في 2023.
- **تفسير:** استمرارية hashrate/ولاء معدّنين/انتشار؛ ليس selfish mining مثبتًا، ولا أفضلية هاش.

#### هـ) حد الانتشار الموحّد (H-A)

| r | ANF | linear max | diff HD | SMT 16-bit |
|---:|---:|---:|---:|---|
| 1–3 | 0 | 0 | 0 | unsat |
| 4 | 16 (سقف) | **1.000** | 91.35 | sat |
| 5 | 16 | 0.0172 (16→97) | 128.28 | sat |
| 6 | 16 | 0.0065 | 128.005 | timeout |
| 7–8 | 16 | 0.0065–0.0086 | 128.01 | timeout |

- **r≤3:** لا تأثير للـ nonce؛ cvc5 يعيد **unsat** لأن الهدف لا يتحقق أصلًا.
- **r=4:** بنية تامة. درجة ANF تصل سقف 16 متغيرًا، وهذا **حد أدنى** (deg ≥16)، وليس درجة دقيقة.
- **r=5:** أثر حقيقي لكنه **قالب-خاص**. عند N=2^19: الرأس 733623 +0.272 بت (z=+17.4)، والرأس 466679 −0.418 بت (z=−26.7). أقصى ارتباط ~0.0096 في الرأسين ويصمد بعد Bonferroni (p~1e-8)، لكن الزوج الأمثل يختلف (9→96 مقابل 2→96) والإشارة تنعكس. ليس distinguisher عالميًا.
- **r=6:** أقصى ارتباط 0.0049–0.0050 وp بعد التصحيح = 1.0؛ إشارة الرأس الثاني (−2.15σ) لا تصمد.
- **SMT متغيّر:** على 733623 يحل 4 و5 ويفشل عند 6. على 446033 يحل 6 في تشغيلين (56.0s و16.3s)، بينما r=5 أعطى sat في 4.7s ثم timeout. الحالة/الزمن يعتمدان على heuristics، وليست حدًا نظيفًا.
- **تصحيح منهجي:** اختبار KS لمسافة هامينغ غير صالح لتوزيع منفصل؛ استُبدل بـchi-square على 32 حاوية متساوية الاحتمال. التكرار محفوظ في `DIFFUSION_REPLICATION.csv`.
- **الحد:** 4–6؛ SMT يبحث عن حل، لا عن انحياز.

### 5.11 جدول الإغلاق

| السؤال | النتيجة |
|---|---|
| 100× قالب؟ | لا |
| انحياز بت/بايت؟ | لا |
| تنبؤ nonce؟ | لا |
| hash/target موحّد؟ | نعم |
| بصمات سلوكية؟ | نعم |
| round shortcut؟ | لا |
| cheap rule؟ | لا (بعد التصحيح) |
| linear 6+ rounds؟ | لا |
| backward 6+ rounds؟ | cvc5: 22 عند 8 بت، 12 عند 12، 6 عند 16 (5 timeout)؛ 20+ لا |
| RNG reuse؟ | لا |
| network edge؟ | لا (streakiness فقط) |
| 1,000 قالب @24؟ | لا انحراف متوسط (0.9984)؛ مرشح 28 بت واحد |
| تكرار 2010 (500)؟ | 1.013، p=0.240؛ لم يتكرر |

---

### 5.12 التكرار الخارجي (BCH)

300 رأس BCH (2017–2023) مقابل 335,791 بلوك BTC:

| البصمة | BCH | BTC | p |
|---|---:|---:|---:|
| nonce bit7 | 45.3% | 42.1% | 0.253 |
| low8 = 0 | 0.33% | 0.58% | 0.574 |
| low8 < 8 | 4.67% | 3.81% | 0.439 |
| version rolling (BIP320) | 50.0% | 47.0% | 0.301 |
| version low16 | 22.0% | 37.6% | 2.7e-8 |

- البصمات الأساسية **متطابقة إحصائيًا** بين BCH وBTC.
- `version low16` يختلف بسبب ترميز version، وليس nonce.
- **النتيجة:** البصمات سلوك عتاد/سباح، وليست خاصة بالبيتكوين أو انحياز SHA-256.
- BSV لم تُختبر: الواجهات المجانية لم توفر رؤوسًا خفيفة.

### 5.13 جسر solver–density (H-B)

45 قالبًا من الـ1,000، cvc5 عند r=5 و16 بت، مهلة 20s:

| المقياس | القيمة |
|---|---:|
| sat | 14 |
| timeout | 31 |

| الكثافة | Spearman ρ | p | n |
|---|---:|---:|---:|
| 24 بت | 0.391 | 0.167 | 14 |
| 28 بت | 0.038 | 0.898 | 14 |
| 32 بت | 0.657 | 0.011 | 14 |

- sat مقابل timeout: p=0.162 / 0.445 / 0.804.
- الارتباط الوحيد المعنوي (32 بت) محسوب على 14 قالبًا بقيم 1–4، ولا يظهر كفرق بين sat/timeout؛ البيانات **مقطوعة**.
- **الحكم:** غير حاسم؛ لا جسر موثوق بين زمن solver وكثافة القالب.

### 5.14 التنقية الشاملة وإعادة الاختبارات

لاختبار ما إذا كانت البصمات مجرد تركيب pool/year، أعدنا تقدير كل بصمة تحت هدف «خلية-موحّدة» (كل خلية pool×year وزن متساوٍ) باستخدام:

- **IPW** بالخلية.
- **Entropy Balancing** (أقصى إنتروبيا) مع عزوم pool/year/version/difficulty/hour.
- **GREG** (معايرة بمساعدة النموذج).
- **TMLE** (يتطابق رياضيًا مع IPW عندما تكون الأوزان ثابتة داخل الخلية).
- **CBPS** لـversion rolling، مع فحص overlap.

| البصمة | خام | IPW | EB | GREG | الفرض |
|---|---:|---:|---:|---:|---:|
| bit7 | 0.4201 | 0.4266 | 0.4365 | 0.4369 | 0.5 |
| low8=0 | 0.00773 | 0.00540 | 0.00592 | 0.00599 | 0.00391 |
| low8<8 | 0.05152 | 0.03958 | 0.03949 | 0.03950 | 0.03125 |

- EB: ESS 241,852 (مقابل 11,667 لـIPW)، أقصى وزن 38.6 (مقابل 4,030)، خطأ موازنة \(8.1\times10^{-6}\).
- كل فترات bit7 تحت 0.5؛ low8=0 فوق 0.00391.
- الضوابط النظيفة (بتا الهاش السابق) بقيت 0.500 وفواصلها تغطي 0.5.
- E-values: 1.55–1.67 لـbit7، و2.1–3.4 لـlow8=0.
- CBPS فشل في الـoverlap (\(e_{\min}=10^{-4}\)، \(SMD=0.79\))، فلا يُفسَّر سببيًا.
- PC-skeleton: 11 حافة تربط year/pool/difficulty بالبصمات.

**الاستنتاج:** التركيب لا يفسّر البصمات؛ هي سلوك scan. التنقية تزيل جزءًا من العامل الأول (تركيب المجمّعات)، لكنها لا تزيل ترتيب العدّاد داخل الجهاز. التعداد الكامل يبقى الطريقة الوحيدة لإزالة العامل الأول بالكامل.

### 5.15 بحث جنائي: بصمات المجمّعات (Forensics)

- **Population fingerprints مستقرة**: bit7 CV ≈ 0.06 لـ bitfury (69 شهرًا). pools have distinct average nonce patterns.
- **Per-block attribution ضعيف**: 31.4% vs 28.5% baseline (lift 1.10×) في split عشوائي؛ **6.8% vs 24.2%** في split زمني (فشل).
- **83 نقطة تغيير (change-points)** عبر 29 مجمّعًا → متسق مع تغييرات firmware/سياسة (ارتباط، لا إثبات سببي).
- **أعمال سابقة:** Óskarsdóttir & Mallett (2021) رصدوا شذوذات nibble في nonce (Patoshi/Zerononce) في الكتل المبكرة؛ تعدادنا الشامل يؤكد طابعها السلوكي ويقيس كثافتها (low8=0: 1.51×، small20: 310×).
- **version_rolling هي السمة الأقوى** (importance 0.002).

**"الضوء":** Change-point detection + Population fingerprinting + Network health monitoring. Per-block attribution غير قابل للتطبيق.

### 5.16 البطارية متعددة التخصصات (Seismology / Fractional / EVT)

**الفكرة:** إن كانت هناك بنية خفية في تتابع الكتل أو في الـ nonces، فقد تكشفها أدوات من مجالات أخرى (الزلازل، السلاسل الكسرية، القيم المتطرفة، الأعداد p-adic).

| # | النظرية | الاختبار | النتيجة | قابل للاستغلال؟ |
|---|---|---|---|---|
| H1 | Poisson | CV=0.983، skew=2.21، KS p≈0 (N ضخم) | ❌ |
| H2 | Hawkes / ETAS | Fano=7.27، branching≈0.00025، time-rescaling KS p=0.209 | ❌ (Poisson بعد معدل متغير) |
| H3 | Hurst / DFA | H≈1 على الاتجاه (زائف)، **H≈0.49 على العوائد** | ❌ (ضوضاء بيضاء) |
| H4 | EVT / GPD | ξ=0.122، مؤشر الذيل 8.2 | ❌ (تباين محدود) |
| H5 | p-adic | أقصى زيادة 0.048 عبر 80 اختبارًا | ❌ |
| H6 | Gauss–Kuzmin | a₁=0.412 مقابل 0.415، p=0.004 هامشي | ❌ (تقطيع/تقريب) |
| H7 | RMT (Marchenko–Pastur) | **لم يُشغَّل** — البنية تفسّرها scan policy | غير مطبَّق |
| H8 | Transfer entropy | **لم يُشغَّل** — لا إشارة قابلة للتنبؤ | غير مطبَّق |

**شفافية:** H7/H8 ذُكرا كاحتمال ولم يُنفّذا، لأن الفحوص المباشرة (H1–H6 + بصمات المجمّعات) تفسّر البنية بالكامل بسياسة السباح. ذكرهما هنا ليس دليلًا، بل تحديد لحدود الدراسة.

**ما لم يُنفّذ لعدم القابلية للتحديد:** IV (لا أداة صالحة)، Synthetic Control (لا وحدات مانحة)، CBPS السببي (فشل overlap: e_min=1e-4)، Conformal (استُبدل بـ Jackknife+)، FCI كامل (غير قابل للتحديد)، برهان Lean 4 (الصياغة غير مكتملة).

## 6. المناقشة

### 6.1 لماذا كل الأنماط سلوكية؟

توزيع الـ nonce الفائز هو:

```
P(nonce) ∝ P(scan order) × P(hash succeeds | nonce)
```

التعداد الكامل يقيس العامل الثاني فقط. النتائج:

- العامل الثاني موحّد (بتات/بايتات/قوالب).
- العامل الأول يحمل كل الأنماط: عدّاد العتاد (`low8=0`، `high8 48/49`، `small20`)، version rolling، nonce bit7.

### 6.2 لماذا التنقية لم تُزل `low8=0`؟

`CleanWeight` يوازن 6 بتات فقط (6,7,28,29,30,31). البتات 0–2 غير مشمولة، وهي التي تحدد `low8=0`. الوزن يزيل أثر السباح/الحقبة، لا ترتيب عدّاد الجهاز. التنقية الشاملة (IPW/EB/GREG) وازنت كل خلايا pool×year، ومع ذلك بقي `low8=0` عند 0.0059–0.0060 (الفرض 0.0039). هذا يؤكد أن العامل المتبقي هو ترتيب العدّاد، لا تركيب العينة.

### 6.3 هل 1,643 قالبًا كافية؟

- **لـ100×:** نعم، وبزيادة. قالب واحد يكفي.
- **لانحراف 1% عند 24 بت:** نعم؛ 1,000 قالب أعطت 0.9984 (p=0.406).
- **لأثر 1.2× عند 32 بت:** الطاقة الإحصائية لا تزال محدودة، حتى مع 1,643 تعدادًا.
- **الاستنتاج:** القيد ليس عدد القوالب، بل حجم الأثر.

### 6.4 ماذا يتطلب كسر SHA-256d؟

1. انحياز بنيوي في 64 جولة (غير موجود في الأدبيات؛ `bmrl` يجد البنية تنتهي عند 5).
2. ثغرة تنفيذ/ASIC (RNG ضعيف، side channel) — تحتاج جهازًا.
3. مستوى الشبكة/الاستراتيجية — مجال مختلف.
4. كمّي — Grover بجذر تربيعي فقط.

---

## 7. الحدود

1. **الأهداف:** 16–32 بت، وليس 80 بت (صعوبة الشبكة). التعداد المباشر عند 80 بت مستحيل (ملايين السنين).
2. **القوالب:** 1,643 تعدادًا، وليست كل القوالب الممكنة.
3. **الأوزان:** وصفية cross-fitted، وليست تصحيحًا سببيًا؛ قد تخلق أنماطًا (`high8`).
4. **Round contribution:** مقياسنا (AUC للهاش المخفض) يختلف عن مقياس `bmrl` (compiler work-share)؛ لا ندّعي مطابقته.
5. **Rule search:** 1,792 قاعدة فقط، وليست 60,000/جولة.
6. **لا ASIC/شبكة:** لا قياس طاقة أو shares.
7. **Holdout:** 2023–2026 لم تُفتح.

---

## 8. الخلاصة

**لا يوجد دليل على انحياز تشفيري قابل للاستغلال في SHA-256d عند المستويات المختبرة.**

- 1,643 تعدادًا كاملًا (143 أساسية + 1,000 إغلاق + 500 تكرار) = **7.056 تريليون هاش**، يُضاف إليها **9.476 تريليون** من مسح كثافة القوالب (9,037,056 قالبًا × 2²⁰) = **16.53 تريليون هاش إجمالًا**.
- تنقيتان للبيانات، 2,062 نمطًا، 4 أهداف ML.
- **1,000 قالب @24: 255,580/256,000 (0.9984، p=0.406)** — لا انحراف متوسط.
- مرشح واحد عند 28 بت (height 53749، 35 مقابل 16، 2.19×) **لم يتكرر** في 500 قالب إضافي (1.013، p=0.240)؛ **شذوذ فردي، لا اكتشاف**.
- **حد الانتشار 4–6:** r=5 أثر قالب-خاص (الزوج والإشارة يتغيران)، r=6 عشوائي؛ cvc5 يصل إلى 22 عند 8 بت و12 عند 12 و6 عند 16 (غير رتيب).
- **BCH:** 300 رأس (2017–2023) تكرر بصمات nonce الأساسية؛ تدعم أصل العتاد/المسح، لا انحياز SHA-256.
- **H-B:** زمن solver عند 5 جولات لا يتنبأ بكثافة 24/28/32 بت بشكل موثوق (بيانات مقطوعة).
- لا 100×، لا انحياز بت/بايت، لا تنبؤ، لا round shortcut، لا cheap rule.
- الأنماط المتكررة الوحيدة سلوكية: `low8=0` (1.51×)، `small20` (310×)، nonce bit7 (42%)، version rolling (90.6% في 2023).

**النتيجة السلبية قوية، لكنها ليست برهان استحالة.** استحالة 100× لم تُثبت؛ ما أُثبت هو غياب الدليل في عائلات محددة وضمن قدرة إحصائية محددة.

**المساهمة المنهجية:** التعداد الكامل يفصل scan policy عن كثافة الهاش. أي دراسة مستقبلية عن "nonce bias" يجب أن تفعل ذلك، وإلا فإنها تقيس ترتيب المسح.

---

## 9. توفر البيانات والشيفرة

- **المستودع:** https://github.com/investorambition-tech/bitcoin-bias-research (رخصة MIT).
- **بيانات nonce النحيفة:** 781,824 صفًا × 6 أعمدة، بصيغتي Parquet وCSV.GZ، مرفقة بالإصدار `v1.0.0`.
- **مدخلات إعادة التشغيل:** `btc-bias-repro-inputs-2009-2023.zip` (156.4 MB) عبر `get_inputs.ps1`، مع تحقق SHA-256.
- **التحقق:** من نسخة جديدة، `01 → 07 → 11` تعيد إنتاج `clean2_frame.parquet` مطابقًا بايتًا ببايت (SHA-256: `ed4376f6…15fcad3`، 781,824 صفًا).
- **الـholdout:** كل كتلة ≥ 781,824 (2023-03-21 → 2026) غير مشمولة في أي أصل منشور.
- لا تحتوي البيانات المنشورة أي معلومات شخصية.

---

## References

1. `luannzin/bmrl` — Bitcoin Mining Research Lab, GitHub, Nov 2026. https://github.com/luannzin/bmrl
2. Canhui Wang, Xiaowen Chu, Yang Qin. *Measurement and Analysis of the Bitcoin Networks: A View from Mining Pools*. IEEE BIGCOM 2020. https://github.com/Canhui/Bitcoin_Mining_Pools
3. K. Nyberg, L. R. Knudsen. *Provable Security Against a Differential Attack*. DAIMI PB-473, 1994.
4. K. Nyberg. *Affine Linear Cryptanalysis*. Cryptography and Communications, 11:367–377, 2019.
5. K. Nyberg. *Linear Approximation of Block Ciphers*. EUROCRYPT 1994.
6. NIST. *FIPS 180-2: Secure Hash Standard*, 2002.
7. A. Back. *Hashcash — A Denial of Service Counter-Measure*, 1997.
8. T. Hanke. *AsicBoost — A Speedup for Bitcoin Mining*. arXiv:1604.00575, 2016.
9. `kamb-code/sha256-r19-preimage` — 20-round SHA-256 preimage, 2026. https://github.com/kamb-code/sha256-r19-preimage
10. `nahiyan/cadical-sha256` — CaDiCaL with SHA-256 routines. https://github.com/nahiyan/cadical-sha256
11. `timfromhcs/sha256-research-framework` — reproducible SHA-256 research framework, 2026. https://github.com/timfromhcs/sha256-research-framework
12. W. Stallings. *Cryptography and Network Security: Principles and Practice*.
13. A. J. Menezes, P. C. van Oorschot, S. A. Vanstone. *Handbook of Applied Cryptography*.
14. M. Óskarsdóttir, J. Mallett. *Strangely mined bitcoins: Empirical analysis of anomalies in the bitcoin blockchain transaction network*. PLoS ONE 16(9): e0258001, 2021. (prior observation of nonce nibble anomalies: Patoshi/Zerononce)

---

## Appendix A — الملفات

| الملف | المحتوى |
|---|---|
| `PREREGISTRATION.md` | الفرضيات قبل التحليل |
| `results/clean2_frame.parquet` | 781,824 بلوكًا، `CleanWeight` |
| `results/CLEAN2_NONCE_SCAN.csv` | 2,062 نمطًا |
| `results/EXACT_SWEEP_CLEAN2_CORRECTED.csv` | 15 قالبًا × 2^32 |
| `results/CLASS_DENSITY_SUMMARY.csv` | كثافة البايتات |
| `results/BIT_MOD16_SUMMARY.csv` | كثافة البتات |
| `results/ROUND_CONTRIBUTION_SUMMARY.csv` | round contribution |
| `results/RULE_SEARCH.csv` | rule search |
| `results/DIFFUSION_BOUNDARY.csv` | H-A: r=1..8 |
| `results/BACKWARD_CVC5_FRONTIER_V2.csv` | cvc5: 22@8، 12@12، 6@16 |
| `results/HEADER_BIAS_EXACT.csv` | H-D: 200 قالب (corrected) |
| `results/NEURAL_DISTINGUISH.csv` | r=4..8 distinguishers |
| `results/CAUSAL_CLEANING_V2.csv` | التنقية الشاملة |
| `results/NEGATIVE_CONTROLS.csv` | ضوابط prev_hash/bit0 |
| `results/E_VALUES.csv` | حساسية الالتباس |
| `results/CBPS_VERSION_ROLLING.csv` | CBPS + overlap |
| `results/CAUSAL_DISCOVERY.csv` | PC-skeleton |
| `results/LOWBYTE_RETEST.csv` | إعادة اختبار البايت |
| `results/experiments.sqlite` | 25 سجلًا |
| `src/*.py` | كل الكود |

## Appendix B — إعادة التشغيل

```powershell
cd .
$py = ".\.venv\Scripts\python.exe"
& $py src\01_build_frame.py
& $py src\07_clean_frame.py
& $py src\11_build_clean2_frame.py
& $py src\08_clean_nonce_scan.py --frame clean2_frame.parquet --weight CleanWeight --tag CLEAN2_NONCE_SCAN.csv
& $py src\03_exact_sweep.py --per-year 1 --frame clean2_frame.parquet --tag EXACT_SWEEP_CLEAN2.csv
& $py src\06_correct_exact.py --input EXACT_SWEEP_CLEAN2.csv --output EXACT_SWEEP_CLEAN2_CORRECTED.csv
& $py src\04_class_density.py --frame clean2_frame.parquet --headers 8
& $py src\05_bit_density.py --frame clean2_frame.parquet --headers 4
& $py src\09_clean_ml.py --frame clean2_frame.parquet --weight CleanWeight --tag CLEAN2_ML_RESULTS.json
& $py src\13_round_contribution.py --nonces 1048576 --headers 3
& $py src\14_rule_search.py --nonces 262144 --perms 100
& $py src\12_gap_tests.py
& $py src\15_registry.py
```
