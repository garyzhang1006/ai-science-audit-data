#!/usr/bin/env python3
"""Draw the paper's three figures from data/out/ CSVs.

  fig1_attribution.pdf  variance-attribution shares, saturated cells in/out
  fig2_bias.pdf         estimated vs true prevalence, one panel per intensity,
                        one line per family (mean over models, band = model range)
  fig3_drift.pdf        per-marker frequency trajectories 2022-2025

Outputs land next to paper.tex. Pure CPU, seconds.
"""
import csv, json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "out"
RES = json.load(open(OUT / "results_fill.json"))

plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})

FAM_COLOR = {"focal": "#d62728", "distmle": "#1f77b4", "excess": "#2ca02c"}
FAM_LABEL = {"focal": "focal words", "distmle": "distributional MLE",
             "excess": "excess vocabulary"}


def fig1():
    inc = RES["ablation_attribution"]
    exc = RES["ablation_attribution_nondegenerate"]
    axes_names = ["family", "vocabulary", "baseline"]
    # The main-effect shares are stored, but the paper also prints the three
    # two-way interaction shares, so we recompute them here from ablation.csv
    # rather than cite a figure that shows only half of what the text reports.
    import csv as _csv
    import statistics as _stat
    _abl = [dict(r, pi=float(r["pi"]), deg=r["degenerate"] == "True")
            for r in _csv.DictReader(open(OUT / "ablation.csv"))]

    def _shares(rows):
        gv = _stat.pvariance([r["pi"] for r in rows])

        def vshare(keyfn):
            g = {}
            for r in rows:
                g.setdefault(keyfn(r), []).append(r["pi"])
            return _stat.pvariance([_stat.mean(v) for v in g.values()]) / gv

        m = {a: vshare(lambda r, a=a: r[a]) for a in axes_names}
        return {
            "family x vocab": vshare(lambda r: (r["family"], r["vocabulary"]))
            - m["family"] - m["vocabulary"],
            "vocab x baseline": vshare(lambda r: (r["vocabulary"], r["baseline"]))
            - m["vocabulary"] - m["baseline"],
            "family x baseline": vshare(lambda r: (r["family"], r["baseline"]))
            - m["family"] - m["baseline"]}

    int_inc = _shares(_abl)
    int_exc = _shares([r for r in _abl if not r["deg"]])
    inter_names = list(int_exc)
    names = axes_names + inter_names
    inc = dict(inc, **int_inc)
    exc = dict(exc, **int_exc)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = range(len(names))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [inc[a] for a in names], w,
           label="saturated cells included", color="#9ecae1")
    ax.bar([i + w / 2 for i in x], [exc[a] for a in names], w,
           label="saturated cells excluded", color="#3182bd")
    for i, a in enumerate(names):
        ax.text(i - w / 2, inc[a] + .01, f"{inc[a]:.2f}", ha="center", fontsize=6)
        ax.text(i + w / 2, exc[a] + .01, f"{exc[a]:.2f}", ha="center", fontsize=6)
    ax.set_xticks(list(x), ["family", "vocab", "baseline",
                            "fam$\\times$voc", "voc$\\times$base",
                            "fam$\\times$base"], fontsize=6.5)
    ax.axvline(2.5, color="#999999", lw=.6, ls=":")
    ax.set_ylabel("share of configuration variance")
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "fig1_attribution.pdf")
    print("fig1_attribution.pdf")


# The scale ladder runs the same 500 light jobs through a provider's 1.5B and 3B
# models, and analyze.py keeps it out of every primary aggregate so a robustness
# arm cannot redefine the result it tests. Figure 2 draws those same aggregates,
# so it carries the same exclusion.
SCALE_MODELS = {"qwen15b", "qwen3b"}


def fig2():
    rows = [r for r in csv.DictReader(open(OUT / "bias_curves.csv"))
            if r["model"] not in SCALE_MODELS]
    for r in rows:
        r["true_pi"], r["est_pi"] = float(r["true_pi"]), float(r["est_pi"])
    intensities = ["light", "rewrite", "generate"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for ax, inten in zip(axes, intensities):
        ax.plot([0, .55], [0, .55], ls="--", lw=.8, color="gray", label="identity")
        for fam in ("focal", "distmle", "excess"):
            pts = defaultdict(list)   # true_pi -> [est per model]
            for r in rows:
                if r["intensity"] == inten and r["family"] == fam:
                    pts[r["true_pi"]].append(r["est_pi"])
            xs = sorted(pts)
            mean = [sum(pts[x]) / len(pts[x]) for x in xs]
            lo = [min(pts[x]) for x in xs]
            hi = [max(pts[x]) for x in xs]
            ax.plot(xs, mean, marker="o", ms=2.5, lw=1.2,
                    color=FAM_COLOR[fam], label=FAM_LABEL[fam])
            ax.fill_between(xs, lo, hi, color=FAM_COLOR[fam], alpha=.15, lw=0)
        ax.set_title({"light": "light copyedit", "rewrite": "paragraph rewrite",
                      "generate": "full generation"}[inten], fontsize=8)
        ax.set_xlabel("true prevalence")
        ax.set_xlim(0, .55)
        ax.set_ylim(0, .55)
    axes[0].set_ylabel("estimated prevalence")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "fig2_bias.pdf")
    print("fig2_bias.pdf")


def fig3():
    rows = list(csv.DictReader(open(OUT / "drift.csv")))
    years = [2022, 2023, 2024, 2025]
    delve = {"delve", "delves", "delved", "delving"}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    delve_end = []
    for r in rows:
        raw = [float(r[str(y)]) for y in years]
        peak = max(raw) or 1.0
        traj = [v / peak for v in raw]
        rec = r["receding"] == "True"
        if r["word"] in delve:
            ax.plot(years, traj, color="#d62728", lw=1.4, zorder=3)
            delve_end.append(traj[-1])
        elif rec:
            ax.plot(years, traj, color="#fb9a99", lw=1.0, zorder=2)
        else:
            ax.plot(years, traj, color="#cccccc", lw=.7, zorder=1)
    ax.axhline(0.7, ls=":", lw=.7, color="gray")
    ax.text(2022.05, 0.71, "70% of peak", fontsize=6, color="gray")
    ax.set_xticks(years)
    ax.set_ylabel("frequency relative to own peak")
    ax.set_xlabel("year")
    ax.set_ylim(0, 1.05)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color="#d62728", lw=1.4, label="delve family (4)"),
        Line2D([], [], color="#fb9a99", lw=1.0, label="other receding (8)"),
        Line2D([], [], color="#cccccc", lw=.7, label="not receding (22)")],
        loc="lower right", frameon=True, framealpha=0.9, edgecolor="none",
        fontsize=6.5)
    fig.tight_layout()
    fig.savefig(ROOT / "fig3_drift.pdf")
    print("fig3_drift.pdf")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
