#!/usr/bin/env python3
"""Document-bootstrap 95% CIs for the Table 1 all-fields readings.

Resamples the 2024 evaluation cohort with replacement (baseline years held
fixed), recomputing each family's estimate per replicate. Per-document
sufficient statistics are precomputed once, so 1,000 replicates run in
seconds. Output: data/out/bootstrap_ci.json.
"""
import json, math, random
from pathlib import Path

import estimators as E

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "out"
REPS = 1000
SEED = 20260815
TARGET = 2024

vocab = sorted(E.load_vocabulary("builtin"))
vset = set(vocab)
idx = {w: i for i, w in enumerate(vocab)}
K = len(vocab) + 1

docs = E.load_corpus()
target_docs = [d for d in docs if d["year"] == TARGET]
print(f"2024 cohort: {len(target_docs)} docs")

# Per-document sufficient statistics for the 2024 cohort.
stats = []
for d in target_docs:
    ts = E.tokens(d["abstract"])
    per_word = [0] * len(vocab)
    oov = 0
    for t in ts:
        i = idx.get(t)
        if i is None:
            oov += 1
        else:
            per_word[i] += 1
    hits = sum(per_word)
    stats.append((len(ts), hits, per_word, oov))

# Fixed (non-resampled) baseline quantities.
fy = E.word_year_freqs(docs, vset)

def excess_from_target(tok_total, per_word_tot, baseline=(2013, 2021)):
    base_years = [y for y in fy if baseline[0] <= y <= baseline[1]]
    excess_mass = 0.0
    for w in vocab:
        xs, ys = [], []
        for y in base_years:
            xs.append(y)
            ys.append(fy[y]["per_word"].get(w, 0) / max(fy[y]["tok"], 1))
        a, b = E._linfit(xs, ys)
        cf = max(a + b * TARGET, 0.0)
        obs = per_word_tot[idx[w]] / max(tok_total, 1)
        excess_mass += max(obs - cf, 0.0)
    return min(excess_mass / LLM_RATE, 1.0)

LLM_RATE = E.reference_marker_rate(vset)
assert LLM_RATE, "data/llm_reference.jsonl missing; run inject.py --mix first"

def profile_H(baseline):
    c = [0.0] * K
    for d in docs:
        if baseline[0] <= d["year"] <= baseline[1]:
            for t in E.tokens(d["abstract"]):
                i = idx.get(t)
                c[(K - 1) if i is None else i] += 1
    s = sum(c) or 1.0
    return [(x + 0.5) / (s + 0.5 * K) for x in c]

H = profile_H((2015, 2019))
p = ROOT / "data" / "llm_reference.jsonl"
cL = [0.0] * K
for line in open(p):
    for t in E.tokens(json.loads(line)["abstract"]):
        i = idx.get(t)
        cL[(K - 1) if i is None else i] += 1
sL = sum(cL) or 1.0
L = [(x + 0.5) / (sL + 0.5 * K) for x in cL]

def distmle_from_counts(counts, grid=400):
    best, best_ll = 0.0, -1e18
    for g in range(grid + 1):
        pi = g / grid
        ll = sum(c * math.log((1 - pi) * h + pi * l + 1e-300)
                 for c, h, l in zip(counts, H, L) if c)
        if ll > best_ll:
            best, best_ll = pi, ll
    return best

rng = random.Random(SEED)
n = len(stats)
res = {"focal": [], "distmle": [], "excess": []}
for r in range(REPS):
    sample = [stats[rng.randrange(n)] for _ in range(n)]
    tok_total = sum(s[0] for s in sample)
    flagged = sum(1 for s in sample if s[1] >= 1)
    res["focal"].append(flagged / n)
    per_word_tot = [0] * len(vocab)
    counts = [0.0] * K
    for tk, h, pw, oov in sample:
        for i, c in enumerate(pw):
            if c:
                per_word_tot[i] += c
                counts[i] += c
        counts[K - 1] += oov
    res["excess"].append(excess_from_target(tok_total, per_word_tot))
    res["distmle"].append(distmle_from_counts(counts))
    if (r + 1) % 200 == 0:
        print(f"rep {r+1}/{REPS}")

out = {}
for fam, vals in res.items():
    vals.sort()
    lo, hi = vals[int(.025 * REPS)], vals[int(.975 * REPS)]
    out[fam] = {"lo": round(lo, 4), "hi": round(hi, 4),
                "halfwidth_pp": round(100 * (hi - lo) / 2, 2)}
    print(fam, out[fam])
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "bootstrap_ci.json").write_text(json.dumps(
    {"reps": REPS, "seed": SEED, "cohort_n": n, "ci95": out}, indent=2))
print("wrote bootstrap_ci.json")
