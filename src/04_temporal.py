#!/usr/bin/env python3
"""F5: temporal recurrence scan (hour, day, month, quarter, timestamp residues, intervals).

Month/quarter expectations are proportional to calendar days, not 1/12 and 1/4,
to avoid the month-length confound.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chisquare
from statsmodels.stats.diagnostic import acorr_ljungbox

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
SPLIT = 586368


def category_fractions(df: pd.DataFrame, label: str, k: int) -> np.ndarray:
    if label in ("month", "quarter"):
        dates = pd.date_range(
            pd.to_datetime(df["timestamp"].min(), unit="s", utc=True).floor("D"),
            pd.to_datetime(df["timestamp"].max(), unit="s", utc=True).floor("D"),
            freq="D",
        )
        cats = dates.month if label == "month" else dates.quarter
        return np.bincount(cats, minlength=k + 1)[1:] / len(dates)
    return np.full(k, 1.0 / k)


def recurrence_table(df: pd.DataFrame, col: str, k: int, label: str,
                     p0s: np.ndarray, start: int = 0) -> pd.DataFrame:
    years = np.sort(df["year"].unique())
    rows = []
    total = len(df)
    vals_all = df[col].to_numpy()
    heights = df["height"].to_numpy()
    years_arr = df["year"].to_numpy()
    for idx, v in enumerate(range(start, start + k)):
        p0 = float(p0s[idx])
        mask = (vals_all == v)
        obs = int(mask.sum()); exp = total * p0
        lift = obs / exp if exp > 0 else np.nan
        p = float(binomtest(obs, total, p0, alternative="two-sided").pvalue)
        disc = heights < SPLIT
        d_obs = int((mask & disc).sum()); d_n = int(disc.sum())
        v_obs = int((mask & ~disc).sum()); v_n = int((~disc).sum())
        d_lift = d_obs / (d_n * p0) if d_n else np.nan
        v_lift = v_obs / (v_n * p0) if v_n else np.nan
        direction = 1 if d_lift >= 1 else -1
        d_p = float(binomtest(d_obs, d_n, p0, alternative="two-sided").pvalue) if d_n else 1.0
        v_p = float(binomtest(v_obs, v_n, p0,
                              alternative="greater" if direction > 0 else "less").pvalue) if v_n else 1.0
        yl, yp, yc = [], [], []
        for y in years:
            sel = years_arr == y
            yo = int((mask & sel).sum()); yn = int(sel.sum())
            yl.append(yo / (yn * p0) if yn else np.nan)
            yp.append(float(binomtest(yo, yn, p0,
                                      alternative="greater" if direction > 0 else "less").pvalue) if yn else 1.0)
            yc.append(yo)
        yl = np.array(yl); yp = np.array(yp); yc = np.array(yc)
        same = (yl >= 1) if direction > 0 else (yl <= 1)
        rows.append({
            "family": label, "category": v, "n": total, "observed": obs,
            "expected": exp, "lift": lift, "p": p,
            "discovery_lift": d_lift, "discovery_p": d_p,
            "validation_lift": v_lift, "validation_p": v_p,
            "replication_ok": ((v_lift >= 1) if direction > 0 else (v_lift <= 1)) and v_p < 0.05,
            "years_same_dir_sig": int((same & (yp < 0.05)).sum()),
            "years_with_ge4": int((yc >= 4).sum()),
            "direction": direction, "n_years": len(years),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(OUT / "study_frame.parquet").sort_values("height").reset_index(drop=True)
    results = []
    spec = [("hour", 24, "hour", 0), ("dow", 7, "dow", 0),
            ("month", 12, "month", 1), ("quarter", 4, "quarter", 1)]
    for col, k, label, start in spec:
        p0s = category_fractions(df, label, k)
        results.append(recurrence_table(df, col, k, label, p0s, start))
    out = pd.concat(results, ignore_index=True)

    chi = []
    for col, k, label, start in spec:
        p0s = category_fractions(df, label, k)
        for y, g in df.groupby("year"):
            counts = np.bincount(g[col].to_numpy(), minlength=start + k)[start:]
            counts = counts.astype(float)
            if counts.sum() == 0:
                continue
            expected = counts.sum() * p0s
            # collapse bins with expected < 5
            keep = expected >= 5
            if keep.sum() >= 2:
                stat, p = chisquare(counts[keep], expected[keep])
            else:
                stat, p = np.nan, np.nan
            chi.append({"family": label, "year": int(y), "n": int(counts.sum()),
                        "chi2": float(stat) if np.isfinite(stat) else np.nan,
                        "p": float(p) if np.isfinite(p) else np.nan})
    chi = pd.DataFrame(chi)

    res = []
    for col, k, label in [("ts_mod_60", 60, "ts_mod_60"), ("ts_mod_300", 300, "ts_mod_300"),
                          ("ts_mod_3600", 3600, "ts_mod_3600")]:
        counts = np.bincount(df[col].to_numpy(), minlength=k).astype(float)
        stat, p = chisquare(counts)
        zero = counts[0]
        res.append({"family": label, "k": k, "n": int(counts.sum()),
                    "zero_count": int(zero), "zero_fraction": zero / counts.sum(),
                    "expected_per_bin": counts.sum() / k,
                    "zero_lift": zero / (counts.sum() / k),
                    "chi2": float(stat), "p": float(p)})

    iv = df.loc[df["interval"] > 0, "interval"].to_numpy(dtype=float)
    interval_stats = {
        "n": int(len(iv)), "mean": float(iv.mean()), "median": float(np.median(iv)),
        "std": float(iv.std()), "p01": float(np.percentile(iv, 1)),
        "p99": float(np.percentile(iv, 99)), "max": float(iv.max()),
    }
    lb = acorr_ljungbox(iv[-200000:], lags=[1, 5, 10, 20], return_df=True)

    ts = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    daily = df.assign(date=ts.dt.floor("D")).groupby("date").size().asfreq("D").fillna(0)
    x = daily.to_numpy(dtype=float); x = x - x.mean()
    freq = np.fft.rfft(x); power = np.abs(freq) ** 2
    periods = len(x) / np.arange(1, len(freq))
    top = np.argsort(power[1:])[::-1][:10] + 1
    fft_top = [{"period_days": float(periods[i]), "power": float(power[i])} for i in top]

    out.to_csv(OUT / "TEMPORAL_CATEGORIES.csv", index=False)
    chi.to_csv(OUT / "TEMPORAL_CHI2_BY_YEAR.csv", index=False)
    pd.DataFrame(res).to_csv(OUT / "TEMPORAL_RESIDUES.csv", index=False)
    pd.DataFrame([interval_stats]).to_csv(OUT / "TEMPORAL_INTERVALS.csv", index=False)
    lb.to_csv(OUT / "TEMPORAL_LJUNG_BOX.csv")
    pd.DataFrame(fft_top).to_csv(OUT / "TEMPORAL_FFT_TOP.csv", index=False)

    print("categories")
    print(out.groupby("family").agg(n=("category", "size"), min_p=("p", "min"),
                                    replication=("replication_ok", "sum"),
                                    years4=("years_same_dir_sig", "max")).to_string())
    print("\nTop categories")
    print(out.sort_values("p").head(20).to_string(index=False))
    print("\nChi2 by year (min p)")
    print(chi.sort_values("p").head(10).to_string(index=False))
    print("\nResidues")
    print(pd.DataFrame(res).to_string(index=False))
    print("\nIntervals", interval_stats)
    print("\nLjung-Box")
    print(lb.to_string())
    print("\nFFT top", fft_top)
    print("saved", OUT)


if __name__ == "__main__":
    main()
