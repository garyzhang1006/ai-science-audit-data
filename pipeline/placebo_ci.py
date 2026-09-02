#!/usr/bin/env python3
"""Uncertainty on the placebo climb that Section 4.3 reads as nonstationarity.

The four placebo readings are ordered, and an ordering of four numbers is not
by itself evidence of a trend, so this resamples each placebo year and reports
both what survives and what does not. Focal filters to the target year, so the
resampling unit is that year's own documents and the rest of the pre-2020 pool
is held fixed inside every replicate.

The paper prints the endpoint gap and its interval, and it prints the replicate
count for the full ordering because that count is the reason it does not claim
the ordering. Both come from here rather than from a one-off script, so a reader
can rerun them.

Usage: python3 pipeline/placebo_ci.py
Writes data/out/placebo_ci.json.
"""
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import estimators as E  # noqa: E402

OUT = ROOT / "data" / "out"
REPS = 1000
YEARS = (2016, 2017, 2018, 2019)
SEED = 20260830


def main():
    docs = E.load_corpus()
    pre = [d for d in docs if d["year"] <= 2019]
    by_year = {y: [d for d in pre if d["year"] == y] for y in YEARS}
    others = {y: [d for d in pre if d["year"] != y] for y in YEARS}

    rng = random.Random(SEED)
    draws = {y: [] for y in YEARS}
    for _ in range(REPS):
        for y in YEARS:
            pool = by_year[y]
            boot = [pool[rng.randrange(len(pool))] for _ in range(len(pool))]
            r = E.FAMILIES["focal"](others[y] + boot, vocabulary="builtin",
                                    target_year=y, baseline=(2010, y - 1))
            draws[y].append(100 * r["pi"])

    def ci(v):
        s = sorted(v)
        return s[int(0.025 * len(s))], s[int(0.975 * len(s))]

    gap = [draws[2019][i] - draws[2016][i] for i in range(REPS)]
    lo, hi = ci(gap)
    mono = sum(1 for i in range(REPS)
               if draws[2016][i] < draws[2017][i] < draws[2018][i] < draws[2019][i])
    out = {
        "seed": SEED, "reps": REPS,
        "per_year_n": {str(y): len(by_year[y]) for y in YEARS},
        "endpoint_gap_pp": round(st.mean(gap), 2),
        "endpoint_ci_pp": [round(lo, 2), round(hi, 2)],
        "reps_2019_above_2016": sum(1 for g in gap if g > 0),
        "reps_full_ordering": mono,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "placebo_ci.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
