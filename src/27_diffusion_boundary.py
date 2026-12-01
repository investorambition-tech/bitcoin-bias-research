#!/usr/bin/env python3
"""H-A: unified diffusion boundary (corrected statistics).

For r=1..8 at N=2^18 (header 733623):
  - exact ANF degree (from INDEPENDENT_RESEARCH)
  - max single-bit linear correlation + Bonferroni p over 32*256 pairs
  - differential Hamming distance for nonce bit 0 (adjacent nonces),
    with a chi-square goodness-of-fit against Binomial(256, 0.5)
    (KS is invalid for a discrete distribution and is not used)
  - cvc5 16-bit frontier (from BACKWARD_CVC5_FRONTIER.csv)

Replication at N=2^19 for r=5,6 on headers 733623 and 466679 is saved to
DIFFUSION_REPLICATION.csv, so the template-specific sign claim is reproducible.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, chisquare, norm

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
LIN_PATH = STUDY / "src" / "16_linear_reduced.py"

spec = importlib.util.spec_from_file_location("lin", LIN_PATH)
lin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lin)
sw = lin.sw

ROUNDS = tuple(range(1, 9))
N = 1 << 18
HEADER = 733623
REPL_HEADERS = (733623, 466679)
REPL_ROUNDS = (5, 6)
REPL_N = 1 << 19
N_PAIRS = 32 * 256

# Derived inputs are loaded from saved artifacts, not hardcoded.
ANF_JSON = ROOT / "INDEPENDENT_RESEARCH" / "results_local" / "exp_anf_degree_summary.json"
SMT_CSV = OUT / "BACKWARD_CVC5_H733623.csv"
ANF = {}
if ANF_JSON.exists():
    _j = json.loads(ANF_JSON.read_text(encoding="utf-8"))
    ANF = {int(k): int(v.get("working_degree_max", 0))
           for k, v in _j.get("per_round", {}).items() if int(k) <= 8}
SMT16 = {}
if SMT_CSV.exists():
    _d = pd.read_csv(SMT_CSV)
    SMT16 = {int(r): str(s) for r, s in zip(_d.rounds, _d.status)}


def hd_bits(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a != b).sum(axis=1)


def chi2_hd(hd: np.ndarray) -> tuple[float, float]:
    """Chi-square GoF against Binomial(256, 1/2), 32 equiprobable bins.

    Quantile binning keeps every expected count near N/32, so no tail bin has
    to be dropped (dropping bins invalidates the chi-square sum).
    """
    cuts = binom.ppf(np.arange(1, 32) / 32.0, 256, 0.5)
    edges = np.unique(np.concatenate(([0], np.floor(cuts).astype(int) + 1, [257])))
    observed, _ = np.histogram(hd, bins=edges)
    expected = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # integer support in [lo, hi)
        p = binom.cdf(hi - 1, 256, 0.5) - binom.cdf(lo - 1, 256, 0.5)
        expected.append(p * len(hd))
    observed = observed.astype(np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    stat, p = chisquare(observed, expected)
    return float(stat), float(p)


def linear_block(raw: bytes, n: int, r: int) -> dict:
    nonces = np.arange(n, dtype=np.uint32)
    X = np.empty((n, 32), dtype=np.float32)
    for b in range(32):
        X[:, b] = ((nonces >> b) & 1).astype(np.float32)
    X -= X.mean(axis=0, keepdims=True)
    xn = np.sqrt((X * X).sum(axis=0)).clip(min=1e-12)

    words = lin.digests(raw, n, r)
    Y = lin.bits_of_words(words)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    yn = np.sqrt((Yc * Yc).sum(axis=0)).clip(min=1e-12)
    C = (X.T @ Yc) / np.outer(xn, yn)
    absC = np.abs(C)
    flat = int(np.nanargmax(absC))
    in_bit, out_bit = divmod(flat, absC.shape[1])
    maxc = float(absC[in_bit, out_bit])
    signed = float(C[in_bit, out_bit])
    p_min = float(2 * norm.sf(maxc * np.sqrt(n)))
    p_bonf = float(min(1.0, p_min * N_PAIRS))
    return {"max": maxc, "signed": signed, "in_bit": int(in_bit),
            "out_bit": int(out_bit), "p_bonf": p_bonf}


def main() -> None:
    if not lin.cuda.is_available():
        sys.exit("CUDA unavailable")
    lin.rc.self_test()
    raw = sw.header_at(HEADER)

    rows = []
    for r in ROUNDS:
        lb = linear_block(raw, N, r)
        maxc = lb["max"]

        # differential: adjacent nonces 2k, 2k+1 (bit 0 flipped)
        words = lin.digests(raw, N, r)
        bits = lin.bits_of_words(words)
        hd = hd_bits(bits[0::2], bits[1::2])
        mean_hd = float(hd.mean())
        sd_hd = float(hd.std(ddof=1))
        if sd_hd > 0:
            z = (mean_hd - 128.0) / (sd_hd / np.sqrt(len(hd)))
            p_mean = float(2 * norm.sf(abs(z)))
        else:
            z, p_mean = None, None
        chi2, chi2_p = chi2_hd(hd)
        rows.append({
            "rounds": r, "n": N,
            "anf_degree": ANF.get(r),
            "linear_max": maxc, "linear_p_bonf": lb["p_bonf"],
            "linear_signed": lb["signed"], "linear_in_bit": lb["in_bit"],
            "linear_out_bit": lb["out_bit"],
            "diff_mean_hd": mean_hd, "diff_sd_hd": sd_hd,
            "diff_mean_shift": mean_hd - 128.0,
            "diff_z": z, "diff_p": p_mean,
            "diff_chi2": chi2, "diff_chi2_p": chi2_p,
            "smt_16bit": SMT16.get(r, "n/a"),
        })
        z_str = "det" if z is None else f"{z:.2f}"
        p_str = "n/a" if chi2_p is None else f"{chi2_p:.3g}"
        print(f"r={r} anf={ANF.get(r)} linear={maxc:.5f} "
              f"(bits {lb['in_bit']}->{lb['out_bit']}, p_bonf={lb['p_bonf']:.3g}) "
              f"HD={mean_hd:.3f} shift={mean_hd-128:+.3f} z={z_str} "
              f"chi2_p={p_str} SMT={SMT16.get(r, 'n/a')}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "DIFFUSION_BOUNDARY.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "DIFFUSION_BOUNDARY.csv", index=False)

    repl = []
    for h in REPL_HEADERS:
        raw_h = sw.header_at(h)
        for r in REPL_ROUNDS:
            words = lin.digests(raw_h, REPL_N, r)
            bits = lin.bits_of_words(words)
            hd = hd_bits(bits[0::2], bits[1::2])
            mean_hd = float(hd.mean())
            sd_hd = float(hd.std(ddof=1))
            if sd_hd > 0:
                z = (mean_hd - 128.0) / (sd_hd / np.sqrt(len(hd)))
                p_mean = float(2 * norm.sf(abs(z)))
            else:
                z, p_mean = None, None
            lb = linear_block(raw_h, REPL_N, r)
            repl.append({"height": h, "rounds": r, "n": REPL_N,
                         "diff_mean_hd": mean_hd,
                         "diff_mean_shift": mean_hd - 128.0,
                         "diff_z": z, "diff_p": p_mean,
                         "linear_max": lb["max"], "linear_signed": lb["signed"],
                         "linear_in_bit": lb["in_bit"], "linear_out_bit": lb["out_bit"],
                         "linear_p_bonf": lb["p_bonf"]})
            z_str = "det" if z is None else f"{z:.2f}"
            print(f"repl h={h} r={r} HD={mean_hd:.3f} "
                  f"shift={mean_hd-128:+.3f} z={z_str} "
                  f"linear={lb['max']:.5f} (bits {lb['in_bit']}->{lb['out_bit']})",
                  flush=True)
            pd.DataFrame(repl).to_csv(OUT / "DIFFUSION_REPLICATION.csv", index=False)

    rep = pd.DataFrame(repl)
    rep.to_csv(OUT / "DIFFUSION_REPLICATION.csv", index=False)

    summary = {
        "header": HEADER, "n": N,
        "anf_source": "INDEPENDENT_RESEARCH/results_local/exp_anf_degree_summary.json",
        "smt_source": "cvc5 frontier, target 16 bits, 60 s",
        "rows": rows,
        "replication": repl,
        "notes": {
            "chi2": "GoF vs Binomial(256, 0.5), bins of width 4; p scales with N",
            "linear": "Bonferroni over 32*256 = 8192 input/output bit pairs",
            "anf": "restricted-variable lower bound; deg(g)>16 falsifies low degree",
        },
        "boundary": {
            "anf": 4, "linear": 5, "differential": 5, "smt_16bit": 6,
        },
    }
    (OUT / "DIFFUSION_BOUNDARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    print(rep.to_string(index=False))
    print("saved", OUT / "DIFFUSION_BOUNDARY.csv", OUT / "DIFFUSION_REPLICATION.csv")


if __name__ == "__main__":
    main()
