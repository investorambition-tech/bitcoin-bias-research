#!/usr/bin/env python3
"""F2: cheap nonce-rule search on full-round target labels.

Train on two real headers, test on two unseen headers.  Rules use only nonce
bits/bytes (1-3 literals, low8, high8, mod16, mod64).  A permutation null
(shuffled labels) calibrates the best-test-rule lift.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "REVERSE_LEARNING_STUDY"
OUT = STUDY / "results"
RC_PATH = STUDY / "src" / "13_round_contribution.py"

spec = importlib.util.spec_from_file_location("rc", RC_PATH)
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
sw = rc.sw

BITS = 10
N = 1 << 18
N_RANDOM_RULES = 1200
SEED = 20261127


def make_rules(rng: np.random.Generator):
    rules = []
    for _ in range(N_RANDOM_RULES):
        k = int(rng.integers(1, 4))
        bits = rng.choice(32, size=k, replace=False)
        vals = rng.integers(0, 2, size=k)
        mask = 0; value = 0
        for b, v in zip(bits, vals):
            mask |= 1 << int(b); value |= int(v) << int(b)
        rules.append(("mask", mask, value, f"bits_{mask:x}_{value:x}"))
    for v in range(256):
        rules.append(("low8", 0xFF, v, f"low8_{v}"))
        rules.append(("high8", 0xFF000000, v << 24, f"high8_{v}"))
    for m in (16, 64):
        for v in range(m):
            rules.append((f"mod{m}", m, v, f"mod{m}_{v}"))
    return rules


def eval_rule(rule, nonce: np.ndarray):
    kind, a, b, _ = rule
    if kind == "mask":
        return (nonce & np.uint32(a)) == np.uint32(b)
    if kind == "low8":
        return (nonce & np.uint32(0xFF)) == np.uint32(b)
    if kind == "high8":
        return (nonce & np.uint32(0xFF000000)) == np.uint32(b)
    if kind == "mod16":
        return (nonce % 16) == b
    if kind == "mod64":
        return (nonce % 64) == b
    raise ValueError(kind)


def evaluate(rule, templates, years):
    sel_tot = hit_tot = n_tot = 0
    for y in years:
        t = templates[y]
        sel = eval_rule(rule, t["nonce"])
        s = int(sel.sum())
        if s == 0:
            continue
        hit_tot += int(t["labels"][sel].sum())
        sel_tot += s
        n_tot += len(t["nonce"])
    if sel_tot == 0 or n_tot == 0:
        return 0.0, 0, 0, 0.0
    base = sum(int(templates[y]["labels"].sum()) for y in years) / n_tot
    lift = (hit_tot / sel_tot) / base if base > 0 else 0.0
    return lift, hit_tot, sel_tot, base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonces", type=int, default=N)
    ap.add_argument("--perms", type=int, default=100)
    args = ap.parse_args()
    if not rc.cuda.is_available():
        sys.exit("CUDA unavailable")
    rc.self_test()

    df = pd.read_parquet(OUT / "clean2_frame.parquet")
    rng = np.random.default_rng(SEED)
    train_years = [2013, 2018]
    test_years = [2016, 2021]
    picks = {}
    for y in train_years + test_years:
        g = df[df.year == y]
        picks[y] = int(rng.choice(g.height.to_numpy()))
    print("train", [picks[y] for y in train_years], "test", [picks[y] for y in test_years],
          "nonces", args.nonces, flush=True)

    templates = {}
    for y, h in picks.items():
        raw = sw.header_at(h)
        full = rc.sample_scores(raw, args.nonces, 64)
        templates[y] = {"height": h, "nonce": np.arange(args.nonces, dtype=np.uint32),
                        "labels": full < (1 << (64 - BITS))}
        print("template", y, h, "hits", int(templates[y]["labels"].sum()), flush=True)

    rules = make_rules(rng)
    scored = []
    for rule in rules:
        lift, hit, sel, base = evaluate(rule, templates, train_years)
        if sel >= 100 and hit >= 5:
            scored.append((lift, hit, sel, rule))
    scored.sort(key=lambda x: -x[0])
    top = scored[:30]
    print("top train rules", [(round(x[0], 3), x[3][3]) for x in top[:5]], flush=True)

    test_rows = []
    for lift_tr, hit_tr, sel_tr, rule in top:
        lift, hit, sel, base = evaluate(rule, templates, test_years)
        p = float(binomtest(hit, sel, base, alternative="greater").pvalue) if sel else 1.0
        test_rows.append({"rule": rule[3], "train_lift": lift_tr, "test_lift": lift,
                          "test_hits": hit, "test_selected": sel, "base": base, "p": p})
    test = pd.DataFrame(test_rows).sort_values("test_lift", ascending=False)
    best = test.iloc[0]

    # permutation null: shuffle labels within each test template, same top rules
    null_max = []
    rules_top = [x[3] for x in top[:10]]
    for _ in range(args.perms):
        perm = {}
        for y in test_years:
            t = templates[y]
            perm[y] = {"height": t["height"], "nonce": t["nonce"],
                       "labels": rng.permutation(t["labels"])}
        lifts = []
        for rule in rules_top:
            lift, hit, sel, base = evaluate(rule, perm, test_years)
            lifts.append(lift)
        null_max.append(max(lifts) if lifts else 0.0)
    null_max = np.array(null_max)
    p_perm = float((null_max >= best["test_lift"]).mean())

    summary = {
        "bits": BITS, "nonces_per_template": args.nonces,
        "train_years": train_years, "test_years": test_years,
        "train_heights": [picks[y] for y in train_years],
        "test_heights": [picks[y] for y in test_years],
        "best_rule": str(best["rule"]), "best_test_lift": float(best["test_lift"]),
        "best_test_p": float(best["p"]), "perm_p": p_perm,
        "null_q95": float(np.quantile(null_max, 0.95)),
        "null_max": float(null_max.max()), "perms": args.perms,
    }
    test.to_csv(OUT / "RULE_SEARCH.csv", index=False)
    (OUT / "RULE_SEARCH.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(test.head(10).to_string(index=False))
    print(json.dumps(summary, indent=2))
    print("saved", OUT / "RULE_SEARCH.csv")


if __name__ == "__main__":
    main()
