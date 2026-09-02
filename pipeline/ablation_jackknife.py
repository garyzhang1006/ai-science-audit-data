#!/usr/bin/env python3
"""Leave-one-cell-out jackknife for the ablation variance decomposition.

The decomposition is fit on 15 non-degenerate cells and the paper printed its
shares with no uncertainty, unlike every other headline number it reports. Six
terms on 15 cells is a thin design, so this measures how far each share moves
when any single cell is dropped, and whether the ordering the paper relies on
survives every drop.

Output: data/out/ablation_jackknife.json
"""
import csv, json
import statistics as stat
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "out"


def shares(rs):
    gv = stat.pvariance([r["pi"] for r in rs])

    def vshare(keyfn):
        g = {}
        for r in rs:
            g.setdefault(keyfn(r), []).append(r["pi"])
        return stat.pvariance([stat.mean(v) for v in g.values()]) / gv

    fam = vshare(lambda r: r["family"])
    voc = vshare(lambda r: r["vocabulary"])
    bas = vshare(lambda r: r["baseline"])
    fv = vshare(lambda r: (r["family"], r["vocabulary"])) - fam - voc
    return {"family": fam, "vocabulary": voc, "baseline": bas, "family_vocab": fv}


def main():
    abl = [dict(r, pi=float(r["pi"]), deg=r["degenerate"] == "True")
           for r in csv.DictReader(open(OUT / "ablation.csv"))]
    clean = [r for r in abl if not r["deg"]]
    full = shares(clean)
    jk = [shares(clean[:i] + clean[i + 1:]) for i in range(len(clean))]

    out = {"n_cells": len(clean), "full": {k: round(v, 4) for k, v in full.items()},
           "jackknife": {}}
    for k in full:
        vals = [j[k] for j in jk]
        out["jackknife"][k] = {"lo": round(min(vals), 4), "hi": round(max(vals), 4),
                               "max_shift": round(max(abs(v - full[k]) for v in vals), 4)}
    # The ordering, not the magnitudes, is what the paper's argument leans on.
    out["family_largest_main_effect_in_all_fits"] = all(
        j["family"] > j["vocabulary"] and j["family"] > j["baseline"] for j in jk)
    (OUT / "ablation_jackknife.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
