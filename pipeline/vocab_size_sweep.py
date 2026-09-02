#!/usr/bin/env python3
"""How much of focal saturation is vocabulary length alone?

Section 4.1 shows focal counting flagging 3,997 of 4,000 documents under the
900-word Kobak-derived list, and the obvious objection is that the published
57% headline used a 228-word list, so a saturation demonstrated at 900 words
might say nothing about the list that produced the headline. We cannot run
Siler's words, which we do not have, but we can run their count.

Vocabulary length is isolated by drawing random subsets of the 900-word list at
several sizes and reporting the flag rate at each, which avoids ranking the
words by anything, because any ranking rule would smuggle a choice into a
measurement about size. One hundred draws per size, from a named seed, because at short list lengths the flag rate depends far more on which words are drawn than on how many, so twenty draws left the mean unstable.

Usage: python3 pipeline/vocab_size_sweep.py
Writes data/out/vocab_size_sweep.json.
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
SIZES = (34, 100, 228, 400, 900)
DRAWS = 100
SEED = 20260830
YEAR = 2024


def main():
    words = sorted(E.load_vocabulary("kobak"))
    docs = [d for d in E.load_corpus() if d["year"] == YEAR]
    rng = random.Random(SEED)
    rows = {}
    for n in SIZES:
        vals = []
        draws = 1 if n == len(words) else DRAWS
        for _ in range(draws):
            sub = words if n == len(words) else rng.sample(words, n)
            path = OUT / "_vocab_tmp.txt"
            path.write_text("\n".join(sub))
            r = E.FAMILIES["focal"](docs, vocabulary=f"custom:{path}",
                                    target_year=YEAR)
            vals.append(100 * r["pi"])
        rows[str(n)] = {"mean_flag_rate": round(st.mean(vals), 2),
                        "min": round(min(vals), 2), "max": round(max(vals), 2),
                        "draws": draws}
        print(f"{n:4d} words  flag rate {rows[str(n)]['mean_flag_rate']:6.2f}%  "
              f"[{rows[str(n)]['min']:.2f}, {rows[str(n)]['max']:.2f}]  n={draws}")
    (OUT / "_vocab_tmp.txt").unlink(missing_ok=True)
    out = {"seed": SEED, "year": YEAR, "n_docs": len(docs),
           "list_size": len(words), "draws_per_size": DRAWS, "by_size": rows}
    (OUT / "vocab_size_sweep.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
