#!/usr/bin/env python3
"""Invert each family's fitted response to a prevalence, with a pinned bootstrap.

Appendix B derives the focal flag rate as an affine function of prevalence and
states that prevalence is identified only after inverting that map. Dividing an
observed reading by a mean recovery ratio is the operation the appendix rules
out, and it is what produced the 118% and 127% endpoints we withdrew.

This script fits est_pi on true_pi by least squares per family and intensity,
inverts each family's own 2024 reading, and bootstraps the grid points to carry
calibration uncertainty into the interval. The seed and the replicate count are
pinned here so the printed intervals in Section 5 have a single source.

Writes data/out/inversion.json. Pure CPU, seconds.
"""
import csv, json, random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "out"

# The scale ladder is a robustness arm and stays out of every primary aggregate.
SCALE = {"qwen15b", "qwen3b"}
SEED = 20260830
REPS = 2000
# Each family's own all-fields 2024 reading, from spread.csv.
READING = {"excess": 0.24017204381205848, "distmle": 0.25, "focal": 0.24725}


def curves():
    pts = defaultdict(list)
    for r in csv.DictReader(open(OUT / "bias_curves.csv")):
        if r["model"] in SCALE:
            continue
        pts[(r["family"], r["intensity"])].append(
            (float(r["true_pi"]), float(r["est_pi"])))
    return pts


def fit(points):
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    b = sxy / sxx
    return my - b * mx, b


def main():
    pts = curves()
    rng = random.Random(SEED)
    res = {}
    for fam in ("excess", "distmle", "focal"):
        for inten in ("light", "rewrite", "generate"):
            P = pts[(fam, inten)]
            a, b = fit(P)
            inv = (READING[fam] - a) / b
            boot = []
            for _ in range(REPS):
                s = [P[rng.randrange(len(P))] for _ in P]
                if len({p[0] for p in s}) < 2:
                    continue
                aa, bb = fit(s)
                if bb > 1e-6:
                    boot.append((READING[fam] - aa) / bb)
            boot.sort()
            res[f"{fam}/{inten}"] = {
                "intercept": a, "slope": b, "inverted_pi": inv,
                "ci95": [boot[int(.025 * len(boot))], boot[int(.975 * len(boot))]],
                "max_est_on_grid": max(p[1] for p in P),
                "reading": READING[fam], "n_boot": len(boot)}
    json.dump(res, open(OUT / "inversion.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k:18s} a={v['intercept']:+.4f} slope={v['slope']:.4f} "
              f"pi={100*v['inverted_pi']:7.1f}%  "
              f"CI [{100*v['ci95'][0]:.1f}, {100*v['ci95'][1]:.1f}]  "
              f"grid max {v['max_est_on_grid']:.4f}")


if __name__ == "__main__":
    main()
