#!/usr/bin/env python3
"""Leave-one-marker-out sensitivity of the Table 1 readings.

The vocabulary ladder in vocab_size_sweep.py shows a presence rule swinging
across random 34-word lists, which asks the same question of the 34-word list
this paper uses, because Table 1 and the agreement claim both sit on it. This
drops each marker in turn, rescores all three families on the 2024 cohort, and
reports how far each reading and the all-fields spread travel.

Usage: python3 pipeline/marker_loo.py
Writes data/out/marker_loo.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import estimators as E  # noqa: E402

OUT = ROOT / "data" / "out"
FAMS = ("excess", "distmle", "focal")
YEAR = 2024


def main():
    V = sorted(E.BUILTIN_MARKERS)
    docs = E.load_corpus()
    tmp = OUT / "_loo_tmp.txt"
    full = {f: 100 * E.FAMILIES[f](docs, vocabulary="builtin", target_year=YEAR)["pi"]
            for f in FAMS}

    rows, per_fam = [], {f: [] for f in FAMS}
    for w in V:
        tmp.write_text("\n".join(x for x in V if x != w))
        cell = {f: 100 * E.FAMILIES[f](docs, vocabulary=f"custom:{tmp}",
                                       target_year=YEAR)["pi"] for f in FAMS}
        for f in FAMS:
            per_fam[f].append(cell[f])
        rows.append({"dropped": w,
                     **{f: round(cell[f], 2) for f in FAMS},
                     "spread": round(max(cell.values()) - min(cell.values()), 2)})
    tmp.unlink(missing_ok=True)

    def worst(f):
        i = max(range(len(V)), key=lambda k: abs(per_fam[f][k] - full[f]))
        return {"marker": V[i], "reading": round(per_fam[f][i], 2),
                "shift_pp": round(abs(per_fam[f][i] - full[f]), 2)}

    out = {"n_markers": len(V), "year": YEAR,
           "full_list": {f: round(full[f], 2) for f in FAMS},
           "range": {f: [round(min(per_fam[f]), 2), round(max(per_fam[f]), 2)]
                     for f in FAMS},
           "largest_single_marker": {f: worst(f) for f in FAMS},
           "spread_range": [round(min(r["spread"] for r in rows), 2),
                            round(max(r["spread"] for r in rows), 2)],
           "per_marker": rows}
    (OUT / "marker_loo.json").write_text(json.dumps(out, indent=1))
    for f in FAMS:
        print(f"{f:8s} {out['range'][f]}  worst {out['largest_single_marker'][f]}")
    print("spread range", out["spread_range"])


if __name__ == "__main__":
    main()
