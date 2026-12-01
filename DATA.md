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

## 5) التحذير

- `pool` هو **نسب تقديري** (من وسوم عامة)، وليس تعريفًا رسميًا.
- `unknown_pool` ليست خطأً؛ هي كتل لم يُنسب مجمّعها.
- البيانات لا تحتوي أي معلومة شخصية.
