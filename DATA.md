# DATA — النسخة النحيفة (Slim Slice)

**الملفان:**

| الملف | الحجم | SHA-256 |
|---|---:|---|
| `btc-nonce-slim-2009-2023.parquet` | 10.9 MB | `698f5a6d55689ef13659f44acfcbccc17eeea1affee2c70f6a0c43b954b1bcd8` |
| `btc-nonce-slim-2009-2023.csv.gz` | 10.7 MB | `56c7538a4f7ecad1439deee044e3462ce43f48ad58df2deb649a18ddcb921d64` |

**التحميل:** من صفحة الإصدار `v1.0.0` → Assets.

---

## 1) المحتوى

| العمود | النوع | الوحدة | الوصف |
|---|---|---|---|
| `height` | int64 | — | ارتفاع الكتلة (0 … 781,823) |
| `timestamp` | int64 | ثانية Unix (UTC) | زمن الكتلة |
| `nonce` | int64 | — | 0 … 2³²−1 |
| `bits` | int64 | — | الهدف المضغوط (compact target) |
| `version` | int64 | — | نسخة الرأس كما هي (قبل فك BIP320) |
| `pool` | string | — | المجمّع المنسوب، أو `unknown` (28.5%) |

- **عدد الصفوف:** 781,824
- **المدى الزمني:** 2009-01-03 → 2023-03-21
- **الترتيب:** تصاعدي حسب `height`
- **المجمّعات:** 138 وسمًا؛ `unknown` = 28.5% (223,101 كتلة)
- **الحجب (holdout):** كل كتلة ≥ 781,824 **غير مشمولة** — تبقى مغلقة.

---

## 2) المصدر

مشتقة من `results/clean2_frame.parquet` (الإطار المنقّى مرتين، أوزان `CleanWeight`) عبر:

```bash
python src/42_export_slim.py
```

لم تُضمَّن أوزان التنقية ولا الأعمدة المشتقة (bit/byte/nonce flags) — يمكن إعادة حسابها في سطر واحد، والملف يبقى صغيرًا.

---

## 3) التحميل والاستخدام

```python
import pandas as pd

df = pd.read_parquet("btc-nonce-slim-2009-2023.parquet")
# أو
df = pd.read_csv("btc-nonce-slim-2009-2023.csv.gz")

print(len(df))                       # 781824
print(df["nonce"].dtype)             # int64
print((df["nonce"] & 0x80 != 0).mean())  # bit7 ≈ 0.42
```

```sql
-- DuckDB
SELECT pool, count(*) AS blocks
FROM 'btc-nonce-slim-2009-2023.parquet'
GROUP BY pool ORDER BY blocks DESC LIMIT 10;
```

---

## 4) الرخصة

نفس رخصة المستودع: **MIT**. بيانات البيتكوين حقائق عامة غير قابلة للحقوق أصلًا؛ النسب والمجمّعات معلومات عامة.

---

## 5) التحذير

- `pool` هو **نسب تقديري** (من وسوم عامة)، وليس تعريفًا رسميًا.
- `unknown` ليست خطأً؛ هي كتل لم يُنسب مجمّعها (28.5%).
- البيانات لا تحتوي أي معلومة شخصية.

---

## 6) مدخلات إعادة التشغيل الكاملة

كل ما يلزم لتشغيل `run_all.ps1` من نسخة جديدة متاح الآن:

| المدخل | المسار داخل المستودع | الحجم | كيف تحصل عليه |
|---|---|---:|---|
| رؤوس 2009–2023 (مضغوطة) | `data/verified/headers_verified.parquet` | 80.5 MB | أصل الإصدار `btc-bias-repro-inputs-2009-2023.zip` |
| نفس الرؤوس بصيغة 80 بايت | `data/verified/headers_verified.bin` | 62.5 MB | نفس الملف المضغوط |
| أوزان التنقية `BIAS_CONTROL_V1` | `data/processed/BIAS_CONTROL_V1/` | 2.7 MB | نفس الملف المضغوط |
| تدقيق التنقية الثانية `DATA_DEBIAS_V2_STAGE_BF` | `results/DATA_DEBIAS_V2_STAGE_BF/` | 22.6 MB | نفس الملف المضغوط |
| سجل المجمّعات | `data/external/pool_ledger_v2/*.csv.gz` | 5.6 MB | **مشمول في المستودع** |

**أمر واحد:**

```powershell
.\get_inputs.ps1
```

ينزّل `btc-bias-repro-inputs-2009-2023.zip` (156.4 MB) من الإصدار `v1.0.0`، يتحقق من SHA-256 (`f43d0fb7…a8848e80`)، ثم يفكّه في المسارات أعلاه.

**تحقق فعلي:** بعد فك الملف وتشغيل `01 → 07 → 11`، خرج `clean2_frame.parquet` **مطابقًا بايتًا ببايت** للأصل (SHA-256: `ed4376f6…15fcad3`)، وعدد الصفوف 781,824.

- `headers_verified.parquet` في الحزمة مقتطع عند **781,824** رأسًا فقط؛ لا يحتوي أي كتلة من الـholdout (≥ 781,824).
- ملف `.bin` أُعيد بناؤه من الرؤوس وتحقّقنا من تطابقه بايتًا ببايت مع بادئة الملف الأصلي (SHA-256 للبادئة: `63b5c6c9…ed29190`).
- ملفات الأوزان تحتفظ بالأعمدة اللازمة فقط (`height, BiasWeight, BiasCore6, BiasYear, BiasCompleteSupport, BiasSparseStratum`)؛ القيم نفسها بلا تغيير.
- الـholdout (2023-03-21 → 2026) **غير مشمول** في أي أصل من أصول الإصدار.

---

## 7) كود مسح كثافة القوالب (9.476T)

- **الكود:** `src/43_template_density.py` (V5, من `sha256d_template_density_v5.py`).
- **النتائج:** `results/V5_REPORT.md`, `V5_SUMMARY.json`, `V5_TESTS.csv`, `V5_DISPERSION.csv`, `FROZEN_MODEL.json`.
- **الأصل (100.6 MB):** `V5_COMPLETE.zip` مرفق بالإصدار `v1.0.0` (يحتوي `V5_TEMPLATE_COUNTS.npz`: 9,037,056 قالبًا).
- **التحقق الذاتي:** `python src/43_template_density.py --self-test` (يتطلب CUDA).
- **النتائج:** Lift = 0.9948، 95% CI [0.9826, 1.0071]، P = 0.799 — لا edge. 100× غير مدعوم.