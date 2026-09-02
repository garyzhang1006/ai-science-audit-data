#!/usr/bin/env python3
"""Run focal counting with Siler's published 228-word list.

The vocabulary-size sweep drew random 228-word subsets of the 900-word
Kobak-derived list because we did not have Siler's words. Table S1 of the
PNAS supplement (pnas.2605754123.sapp.pdf) lists them, and
data/siler_focal_228.txt is that table transcribed one word per line, so the
published list can now be run through the same presence rule as the other
vocabularies. Flag rates are reported for every corpus year, with hit
thresholds of one, two and three, because the pre-2023 years are the human
floor of the list and a presence rule is only interpretable next to it.

Usage: python3 pipeline/siler_list_run.py
Writes data/out/siler_list_run.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import estimators as E  # noqa: E402

LIST = ROOT / "data" / "siler_focal_228.txt"
OUT = ROOT / "data" / "out" / "siler_list_run.json"


def main():
    vocab = E.load_vocabulary(f"custom:{LIST}")
    kobak = E.load_vocabulary("kobak")
    docs = E.load_corpus()
    by_year = {}
    for y in sorted({d["year"] for d in docs}):
        ds = [d for d in docs if d["year"] == y]
        hits = [sum(t in vocab for t in E.tokens(d["abstract"])) for d in ds]
        by_year[str(y)] = {
            "n": len(ds),
            "flag_rate_min1": round(100 * sum(h >= 1 for h in hits) / len(ds), 2),
            "flag_rate_min2": round(100 * sum(h >= 2 for h in hits) / len(ds), 2),
            "flag_rate_min3": round(100 * sum(h >= 3 for h in hits) / len(ds), 2),
            "mean_hits": round(sum(hits) / len(ds), 3),
        }
        print(f"{y}  n={len(ds)}  flag>=1 {by_year[str(y)]['flag_rate_min1']:6.2f}%"
              f"  >=2 {by_year[str(y)]['flag_rate_min2']:6.2f}%"
              f"  >=3 {by_year[str(y)]['flag_rate_min3']:6.2f}%")
    docs24 = [d for d in docs if d["year"] == 2024]
    top = Counter(t for d in docs24 for t in set(E.tokens(d["abstract"])) if t in vocab)
    out = {"list": LIST.name, "list_size": len(vocab),
           "overlap_with_kobak_900": len(vocab & kobak),
           "by_year": by_year,
           "top_words_2024_doc_counts": top.most_common(20)}
    OUT.write_text(json.dumps(out, indent=1))
    print("overlap with 900-word list:", len(vocab & kobak))


if __name__ == "__main__":
    main()
