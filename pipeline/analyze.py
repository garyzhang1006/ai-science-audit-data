#!/usr/bin/env python3
"""Audit analyses: spread table, ablation, bias curves, placebos, drift.

Outputs data/out/results_fill.json keyed to the paper's \\TK markers, plus
CSVs per figure. Matplotlib figures are drawn only if matplotlib is present;
the CSVs always suffice to rebuild them.

Steps (each skips cleanly if its inputs are missing):
  spread    -- three families on the identical corpus, per stratum  (Table 1)
  ablation  -- component swaps: vocabulary x baseline x form        (Fig 1)
  bias      -- estimated vs true prevalence on the injection mixes  (Fig 2)
  placebo   -- zero-prevalence readings: pre-2020 mixes at pi=0 and
               the post-2022 caveat set
  drift     -- per-marker-word 2023->2025 frequency trajectories, the
               recession measurement feeding the identification section (Fig 3)
"""
import json, csv, itertools
from pathlib import Path

import estimators as E

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "out"

STRATA = {"all": ("pubmed", "arxiv"), "biomed": ("pubmed",), "cs": ("arxiv",)}
VOCABS = ["builtin", "kobak"]
BASELINES = [(2013, 2021), (2015, 2019), (2010, 2021)]


def available_vocabs():
    out = []
    for v in VOCABS:
        try:
            E.load_vocabulary(v)
            out.append(v)
        except SystemExit:
            print(f"[warn] vocabulary '{v}' unavailable, skipping")
    return out


def spread(results):
    rows = []
    for name, sources in STRATA.items():
        docs = E.load_corpus(sources)
        if not docs:
            continue
        for fam, fn in E.FAMILIES.items():
            r = fn(docs, vocabulary="builtin", target_year=2024)
            rows.append({"stratum": name, "family": fam, "pi": r["pi"]})
    _csv("spread.csv", rows)
    results["spread"] = rows
    pis = [r["pi"] for r in rows if r["stratum"] == "all" and r["pi"] == r["pi"]]
    if len(pis) >= 2:
        results["spread_pp_all"] = round(100 * (max(pis) - min(pis)), 1)


def ablation(results):
    docs = E.load_corpus()
    if not docs:
        return
    rows = []
    for fam, vocab, base in itertools.product(E.FAMILIES, available_vocabs(), BASELINES):
        r = E.FAMILIES[fam](docs, vocabulary=vocab, baseline=base, target_year=2024)
        rows.append({"family": fam, "vocabulary": vocab, "baseline": f"{base[0]}-{base[1]}",
                     "pi": r["pi"]})
    # A configuration that flags essentially every document is saturated, not
    # informative: focal + a 900-word vocabulary flags 3997/4000 2024 docs
    # because focal's rule is ">= 1 marker present". Such a cell carries almost
    # all the between-group variance and inverts the attribution, so mark it
    # and report the decomposition both with and without.
    for r in rows:
        r["degenerate"] = r["pi"] == r["pi"] and (r["pi"] > 0.99 or r["pi"] < 0.01)
    _csv("ablation.csv", rows)
    results["ablation"] = rows

    # variance attribution: share of pi-variance explained by each swapped axis
    import statistics

    def _attr(rs):
        gv = statistics.pvariance([r["pi"] for r in rs])
        out = {}
        for axis in ("family", "vocabulary", "baseline"):
            groups = {}
            for r in rs:
                groups.setdefault(r[axis], []).append(r["pi"])
            between = statistics.pvariance([statistics.mean(v) for v in groups.values()]) if len(groups) > 1 else 0.0
            out[axis] = round(between / gv, 3) if gv else None
        return out

    ok = [r for r in rows if r["pi"] == r["pi"]]
    clean = [r for r in ok if not r["degenerate"]]
    if len(ok) > 3:
        results["ablation_attribution"] = _attr(ok)
    if len(clean) > 3 and len(clean) < len(ok):
        results["ablation_attribution_nondegenerate"] = _attr(clean)
        results["ablation_degenerate_cells"] = [
            {k: r[k] for k in ("family", "vocabulary", "baseline", "pi")}
            for r in ok if r["degenerate"]]


def bias(results):
    mixes = sorted((DATA / "inject").glob("mix_*.jsonl"))
    if not mixes:
        print("[skip] bias: no injection mixes yet")
        return
    # Mixture docs are all stamped year=2024 so the target-year families see
    # them. That alone leaves excess and distmle with an EMPTY baseline window
    # (their human counterfactual is fit on years 2015-2019), which pins the
    # distmle MLE at the grid edge and makes excess undefined. So we append a
    # scaffold of guaranteed-human documents at their real years: the pre-2020
    # corpus minus the abstracts that were sent for injection. focal is
    # unaffected -- it filters to year == target_year, which excludes the
    # scaffold by construction.
    used = set(json.loads((DATA / "inject" / "holdout_ids.json").read_text()))
    scaffold = [d for d in E.load_corpus()
                if d["year"] <= 2019 and d["id"] not in used]
    print(f"[bias] human baseline scaffold: {len(scaffold)} docs")

    rows = []
    for m in mixes:
        # Split from the right: the leading token is always "mix", the last two
        # are intensity and pi, and whatever sits between them is the model tag.
        # A tag containing an underscore used to crash this line.
        head, intensity, pi_s = m.stem.rsplit("_", 2)
        model = head.split("_", 1)[1]
        labeled_pi = int(pi_s) / 100
        docs = [json.loads(l) for l in open(m)]
        # The realized prevalence is not always the labeled one: inject.py caps
        # the human side at the size of the held-out pool, so the pi=0.01 grid
        # point is really ~0.014. Score against what is actually in the file.
        n_llm = sum(1 for d in docs if d.get("truth") == "llm")
        true_pi = n_llm / len(docs)
        for d in docs:
            d["year"] = 2024
        evalset = docs + scaffold
        for fam in ("focal", "distmle", "excess"):
            r = E.FAMILIES[fam](evalset, vocabulary="builtin", target_year=2024,
                                baseline=(2015, 2019))
            rows.append({"model": model, "intensity": intensity,
                         "labeled_pi": labeled_pi, "true_pi": round(true_pi, 4),
                         "family": fam, "est_pi": r["pi"]})
    _csv("bias_curves.csv", rows)
    results["bias_curves"] = rows

    # Recovery ratios per family: estimated / true, averaged over the grid
    # points at or above 10% true prevalence (below that the ratio is dominated
    # by the estimators' floor rather than by their response to prevalence).
    # The scale ladder is a robustness arm, not part of the primary corpus. Pooling
    # its two extra editors into the headline recovery silently moved the light
    # figure from 0.30 to 0.272 the first time it ran, which would have let a
    # robustness check redefine the result it was meant to test. The primary
    # aggregate stays on the three original editors, one per provider.
    SCALE_MODELS = {"qwen15b", "qwen3b"}

    def _recovery(intensity, fam=None, models=None):
        rs = [r for r in rows if r["intensity"] == intensity and r["true_pi"] >= 0.10
              and r["est_pi"] == r["est_pi"] and (fam is None or r["family"] == fam)
              and (r["model"] in models if models else r["model"] not in SCALE_MODELS)]
        return round(sum(r["est_pi"] / r["true_pi"] for r in rs) / len(rs), 3) if rs else None

    results["light_recovery_share"] = _recovery("light")
    results["recovery_by_family"] = {
        inten: {f: _recovery(inten, f) for f in ("focal", "distmle", "excess")}
        for inten in ("light", "rewrite", "generate")}

    # Scale ladder: the same 500 light jobs through one provider's 1.5B, 3B and
    # 7B instruction-tuned models, so the contrast isolates editor size from
    # editor identity.
    ladder = {}
    for tag, label in (("qwen15b", "1.5B"), ("qwen3b", "3B"), ("qwen2.5", "7B")):
        ladder[label] = {"model_tag": tag,
                         "mean": _recovery("light", None, {tag}),
                         **{f: _recovery("light", f, {tag})
                            for f in ("focal", "distmle", "excess")}}
    means = [v["mean"] for v in ladder.values() if v["mean"] is not None]
    provider = {m: _recovery("light", None, {m}) for m in ("qwen2.5", "mistral", "phi")}
    pv = [v for v in provider.values() if v is not None]
    results["scale_ladder"] = {
        "by_size": ladder,
        "range_pp": round(100 * (max(means) - min(means)), 1) if means else None,
        "provider_range_pp": round(100 * (max(pv) - min(pv)), 1) if pv else None,
        "provider": provider}


def placebo(results):
    docs = E.load_corpus()
    pre = [d for d in docs if d["year"] <= 2019]
    if not pre:
        return
    # All three families, not just focal: Section 4.2 reports one placebo
    # reading per family. Every document here is pre-2020 and so guaranteed
    # human, meaning any nonzero reading is the estimator's false-positive
    # floor. The baseline window is held below each target year so the
    # counterfactual is fit on data that does not include the year being read.
    rows = []
    for y in (2016, 2017, 2018, 2019):
        for fam in ("focal", "distmle", "excess"):
            r = E.FAMILIES[fam](pre, vocabulary="builtin", target_year=y,
                                baseline=(2010, y - 1))
            rows.append({"family": fam, "year": y, "pi": r["pi"]})
    _csv("placebo.csv", rows)
    results["placebo"] = rows


def drift(results):
    docs = E.load_corpus()
    vocab = E.load_vocabulary("builtin")
    fy = E.word_year_freqs(docs, vocab)
    years = [y for y in (2022, 2023, 2024, 2025) if y in fy]
    if len(years) < 3:
        print("[skip] drift: needs 2022-2025 coverage")
        return
    rows, receding = [], 0
    for w in sorted(vocab):
        traj = {y: fy[y]["per_word"].get(w, 0) / max(fy[y]["tok"], 1) for y in years}
        peak = max(traj, key=lambda y: traj[y])
        rec = peak < years[-1] and traj[years[-1]] < 0.7 * traj[peak]
        receding += rec
        rows.append({"word": w, **{str(y): traj[y] for y in years}, "receding": rec})
    _csv("drift.csv", rows)
    results["drift_receding_k"] = receding
    results["drift_total_m"] = len(rows)


def _csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[out] {name} ({len(rows)} rows)")


def census(results):
    """Corpus size and composition -- the paper's \\TK{N} markers."""
    docs = E.load_corpus()
    if not docs:
        return
    from collections import Counter
    results["corpus_n"] = len(docs)
    results["corpus_by_source"] = dict(Counter(d["source"] for d in docs))
    results["corpus_year_range"] = [min(d["year"] for d in docs),
                                    max(d["year"] for d in docs)]
    results["corpus_n_2024"] = sum(1 for d in docs if d["year"] == 2024)
    print(f"[out] corpus census: {len(docs)} abstracts")


if __name__ == "__main__":
    results = {}
    census(results)
    spread(results)
    ablation(results)
    bias(results)
    placebo(results)
    drift(results)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_fill.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"[out] results_fill.json with keys: {sorted(results)}")
