#!/usr/bin/env python3
"""Battery F: numeric provenance. Every headline number is recomputed from raw
data and compared against what paper.tex prints.

The other batteries read the released CSVs, which is the same source the paper
was written from, so they cannot catch a number that was mis-derived on the way
into the text. This battery goes back to data/corpus and data/inject and counts.

Three defects that reached a finished draft motivated each design choice here:
  * a token denominator inferred from a minimum rate instead of counted (the
    published figure was half the true one), so F13 counts tokens directly;
  * a false-positive rate quoted from a mixed cell instead of the human-only
    pool (5.4 against 5.22), so F09 and F10 separate the two populations;
  * a rising/falling split that reproduced under no tested rule (18/4 against
    17/5), so F15 recomputes the split from the trajectories.

  python3 scan_battery_f.py
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import estimators as E  # noqa: E402

TEX = (ROOT / "paper.tex").read_text()
OUT = ROOT / "data" / "out"
FIGSRC = (ROOT / "pipeline" / "figures.py").read_text()
HIST = OUT / "scan_history_f.jsonl"


def says(pattern):
    """True when paper.tex contains the pattern. Numbers are matched with the
    LaTeX escaping the source actually uses."""
    return re.search(pattern, TEX) is not None


def near(a, b, tol):
    return abs(a - b) <= tol


def dedup(docs):
    seen, out = set(), []
    for d in docs:
        if d["id"] not in seen:
            seen.add(d["id"])
            out.append(d)
    return out


def _threshold_sweep():
    """Receding-marker count as the 70%-of-peak rule is swept."""
    rows = list(csv.DictReader(open(OUT / "drift.csv")))
    out = {}
    for thr in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90):
        n = 0
        for r in rows:
            ys = {y: float(r[str(y)]) for y in (2022, 2023, 2024, 2025)}
            peak_y = max(ys, key=lambda y: ys[y])
            if ys[peak_y] > 0 and peak_y < 2025 and ys[2025] < thr * ys[peak_y]:
                n += 1
        out[thr] = n
    return out


def _bound_range(intensity):
    """Corrected 2024 prevalence when one provider supplies the recovery ratio."""
    rows = [r for r in csv.DictReader(open(OUT / "bias_curves.csv"))
            if r["intensity"] == intensity and float(r["true_pi"]) >= 0.10]
    per = {}
    for m in ("qwen2.5", "mistral", "phi"):
        cells = [r for r in rows if r["model"] == m]
        per[m] = sum(float(r["est_pi"]) / float(r["true_pi"]) for r in cells) / len(cells)
    reading = 0.2473
    return (round(100 * reading / max(per.values())), round(100 * reading / min(per.values())))

def _fam_recovery(fam, intensity):
    rows = [r for r in csv.DictReader(open(OUT / "bias_curves.csv"))
            if r["family"] == fam and r["intensity"] == intensity
            and r["model"] not in ("qwen15b", "qwen3b")
            and float(r["true_pi"]) >= 0.10]
    return sum(float(r["est_pi"]) / float(r["true_pi"]) for r in rows) / len(rows)


def _fam_bounds(fam, reading):
    """Each family's own 2024 reading corrected by its own recovery ratios."""
    return (round(reading / _fam_recovery(fam, "generate")),
            round(reading / _fam_recovery(fam, "light")))


def _focal_top_ratio():
    rows = [r for r in csv.DictReader(open(OUT / "bias_curves.csv"))
            if r["family"] == "focal" and r["intensity"] == "generate"
            and r["model"] not in ("qwen15b", "qwen3b")
            and abs(float(r["true_pi"]) - 0.5) < 1e-9]
    return sum(float(r["est_pi"]) / float(r["true_pi"]) for r in rows) / len(rows)


def _all_curves_rise():
    """Every model-by-intensity curve rises with true prevalence, per family."""
    cells = {}
    for r in csv.DictReader(open(OUT / "bias_curves.csv")):
        if r["model"] in ("qwen15b", "qwen3b"):
            continue
        cells.setdefault((r["family"], r["model"], r["intensity"]),
                         {})[float(r["true_pi"])] = float(r["est_pi"])
    out = {}
    for (fam, _, _), d in cells.items():
        ys = [d[x] for x in sorted(d)]
        out[fam] = out.get(fam, 0) + (1 if all(b >= a for a, b in zip(ys, ys[1:])) else 0)
    return out

def _heldout_marker_count():
    """Held-out human abstracts carrying at least one builtin marker.

    The pool is the pre-2020 corpus minus the 500 abstracts the injector drew,
    read back from holdout_ids.json rather than redrawn, so this reproduces the
    denominator the appendix prints instead of approximating it.
    """
    import json as _json
    import inject as INJ
    used = set(_json.loads((INJ.INJ / "holdout_ids.json").read_text()))
    pool = [d for d in INJ.load_corpus_years(2010, 2019) if d["id"] not in used]
    V = set(w.lower() for w in E.BUILTIN_MARKERS)
    hits = sum(1 for d in pool
               if V & set(re.findall(r"[a-z]+", d["abstract"].lower())))
    return hits, len(pool)


def _abstract_body_mismatch():
    """Percentages and decimals in the abstract that appear nowhere in the body.

    says() searches the whole file, so a pin on a figure the abstract and the
    body both carry keeps passing when only one of them changes. This reads the
    two spans apart and reports any abstract figure the body does not repeat.
    """
    a0 = TEX.index(r"\begin{abstract}")
    a1 = TEX.index(r"\end{abstract}")
    b1 = TEX.index(r"\begin{thebibliography}")
    abstract, body = TEX[a0:a1], TEX[a1:b1]
    nums = set(re.findall(r"\d+\.\d+|\d+(?=\\%)", abstract))
    return sorted(n for n in nums if n not in body)


def _focal_crossings():
    """True prevalence at which focal counting meets the identity line."""
    from collections import defaultdict
    by = defaultdict(dict)
    for r in csv.DictReader(open(OUT / "bias_curves.csv")):
        if r["family"] != "focal" or r["model"] in ("qwen15b", "qwen3b"):
            continue
        by[r["intensity"]].setdefault(float(r["true_pi"]), []).append(float(r["est_pi"]))
    out = {}
    for inten, d in by.items():
        pts = sorted((p, sum(v) / len(v)) for p, v in d.items())
        for (p0, e0), (p1, e1) in zip(pts, pts[1:]):
            if (e0 - p0) > 0 >= (e1 - p1):
                out[inten] = round(p0 + (e0 - p0) * (p1 - p0) / ((e0 - p0) - (e1 - p1)), 3)
                break
    return out


def _fig2_light_top():
    """Plotted mean and band at the top grid point, light copyediting."""
    from collections import defaultdict
    pts = defaultdict(list)
    for r in csv.DictReader(open(OUT / "bias_curves.csv")):
        if (r["intensity"] == "light" and r["family"] == "distmle"
                and r["model"] not in ("qwen15b", "qwen3b")
                and abs(float(r["true_pi"]) - 0.5) < 1e-9):
            pts["v"].append(float(r["est_pi"]))
    v = pts["v"]
    return len(v), round(sum(v) / len(v), 4)


def _fill_drift():
    """Aggregates in results_fill.json that no longer follow from the curves."""
    rows = list(csv.DictReader(open(OUT / "bias_curves.csv")))
    d = json.load(open(OUT / "results_fill.json"))
    scale = ("qwen15b", "qwen3b")

    def rec(inten, fam=None, models=None):
        rs = [r for r in rows if r["intensity"] == inten
              and float(r["true_pi"]) >= 0.10
              and (fam is None or r["family"] == fam)
              and (r["model"] in models if models else r["model"] not in scale)]
        return round(sum(float(r["est_pi"]) / float(r["true_pi"]) for r in rs) / len(rs), 3)

    bad = []
    if rec("light") != d["light_recovery_share"]:
        bad.append(("light_recovery_share", d["light_recovery_share"], rec("light")))
    for inten, fams in d["recovery_by_family"].items():
        for fam, v in fams.items():
            if rec(inten, fam) != v:
                bad.append((f"{inten}/{fam}", v, rec(inten, fam)))
    for label, cell in d["scale_ladder"]["by_size"].items():
        got = rec("light", None, {cell["model_tag"]})
        if got != cell["mean"]:
            bad.append((f"ladder/{label}", cell["mean"], got))
    return bad


def run():
    V = set(E.BUILTIN_MARKERS)

    # ---- corpus census, counted from the shipped jsonl files ----
    all_docs = E.load_corpus(("pubmed", "arxiv"))
    ids = [d["id"] for d in all_docs]
    n_rec, n_uni = len(ids), len(set(ids))
    arx = E.load_corpus(("arxiv",))
    pub = E.load_corpus(("pubmed",))
    arx_rep = len(arx) - len(set(d["id"] for d in arx))
    pub_rep = len(pub) - len(set(d["id"] for d in pub))
    c24 = [d for d in all_docs if d["year"] == 2024]
    c24_uni = len(set(d["id"] for d in c24))

    # ---- Table 1, recomputed, as harvested and deduplicated ----
    strata = {"all": ("pubmed", "arxiv"), "biomed": ("pubmed",), "cs": ("arxiv",)}
    tab, tab_dd = {}, {}
    for name, src in strata.items():
        docs = E.load_corpus(src)
        dd = dedup(docs)
        for fam, fn in E.FAMILIES.items():
            tab[(name, fam)] = 100 * fn(docs, vocabulary="builtin", target_year=2024)["pi"]
            tab_dd[(name, fam)] = 100 * fn(dd, vocabulary="builtin", target_year=2024)["pi"]
    max_delta = max(abs(tab_dd[k] - tab[k]) for k in tab)
    spread_all = max(tab[("all", f)] for f in E.FAMILIES) - min(tab[("all", f)] for f in E.FAMILIES)
    spread_cs = max(tab[("cs", f)] for f in E.FAMILIES) - min(tab[("cs", f)] for f in E.FAMILIES)
    spread_bio = max(tab[("biomed", f)] for f in E.FAMILIES) - min(tab[("biomed", f)] for f in E.FAMILIES)

    # ---- the false-positive rate and the grid minimum are different sets ----
    cell = [json.loads(l) for l in open(ROOT / "data/inject/mix_phi_light_01.jsonl")]
    hum = [d for d in cell if d["truth"] == "human"]
    llm = [d for d in cell if d["truth"] != "human"]
    hit = lambda ds: sum(1 for d in ds if any(t in V for t in E.tokens(d["abstract"])))
    a_H = 100 * hit(hum) / len(hum)
    grid_min_cell = 100 * (hit(hum) + hit(llm)) / len(cell)
    llm_rate = 100 * hit(llm) / len(llm)
    curves = list(csv.DictReader(open(OUT / "bias_curves.csv")))
    # Primary grid only: a ladder cell can dip below the three-editor minimum
    # the paper reports, which is a different quantity.
    grid_min = 100 * min(float(r["est_pi"]) for r in curves
                         if r["family"] == "focal"
                         and r["model"] not in ("qwen15b", "qwen3b"))

    # ---- drift: token bases counted, never inferred from a minimum rate ----
    tok_by_year = Counter()
    for d in all_docs:
        tok_by_year[d["year"]] += len(E.tokens(d["abstract"]))
    drift = list(csv.DictReader(open(OUT / "drift.csv")))
    recede = [r for r in drift if r["receding"] == "True"]
    nonrec = [r for r in drift if r["receding"] == "False"]
    rising = [r for r in nonrec if float(r["2025"]) > float(r["2024"])]
    falling = len(nonrec) - len(rising)

    # ---- ablation: degenerate cells and the variance decomposition ----
    import statistics as stat
    abl = [dict(r, pi=float(r["pi"]), deg=r["degenerate"] == "True")
           for r in csv.DictReader(open(OUT / "ablation.csv"))]
    abl_clean = [r for r in abl if not r["deg"]]
    gv = stat.pvariance([r["pi"] for r in abl_clean])

    def vshare(keyfn, rs=abl_clean):
        g = {}
        for r in rs:
            g.setdefault(keyfn(r), []).append(r["pi"])
        return stat.pvariance([stat.mean(v) for v in g.values()]) / gv

    a_fam, a_voc, a_bas = (vshare(lambda r: r["family"]),
                           vshare(lambda r: r["vocabulary"]),
                           vshare(lambda r: r["baseline"]))
    inter_fv = vshare(lambda r: (r["family"], r["vocabulary"])) - a_fam - a_voc
    inter_vb = vshare(lambda r: (r["vocabulary"], r["baseline"])) - a_voc - a_bas
    inter_fb = vshare(lambda r: (r["family"], r["baseline"])) - a_fam - a_bas
    sat = max(r["pi"] for r in abl)

    # ---- placebo readings, per family, from placebo.csv ----
    plc = list(csv.DictReader(open(OUT / "placebo.csv")))
    pf = {f: sorted((int(r["year"]), round(100 * float(r["pi"]), 2))
                    for r in plc if r["family"] == f)
          for f in ("focal", "excess", "distmle")}

    # ---- injection: intensity labels and recovery ratios ----
    # The scale ladder's two editors are a robustness arm. They must be excluded
    # from every primary aggregate here for the same reason analyze.py excludes
    # them, since pooling them moved the headline light recovery from 0.30 to
    # 0.272 and would have made this battery report the paper as wrong.
    SCALE_MODELS = {"qwen15b", "qwen3b"}

    iv = json.load(open(OUT / "intensity_validation.json"))
    ret_all = {k: v["retention_mean"] for k, v in iv["by_intensity"].items()}
    ret_lm_all = {k.split("/")[1]: v["retention"] for k, v in iv["by_intensity_model"].items()
                  if k.startswith("light/")}
    ret_lm = {k: v for k, v in ret_lm_all.items() if k not in SCALE_MODELS}
    bc_all = [dict(r, true_pi=float(r["true_pi"]), est_pi=float(r["est_pi"]))
              for r in csv.DictReader(open(OUT / "bias_curves.csv"))]
    bc = [r for r in bc_all if r["model"] not in SCALE_MODELS]

    # by_intensity pools every editor, so recompute the primary retention means
    # from the per-model entries with the ladder dropped.
    def _ret(inten):
        vals = [v["retention"] for k, v in iv["by_intensity_model"].items()
                if k.startswith(inten + "/") and k.split("/")[1] not in SCALE_MODELS]
        return sum(vals) / len(vals) if vals else ret_all.get(inten)

    ret = {k: _ret(k) for k in ret_all}

    def recov(inten, fam=None, model=None, rows=None):
        src = rows if rows is not None else bc
        rs = [r for r in src if r["intensity"] == inten and r["true_pi"] >= 0.10
              and (fam is None or r["family"] == fam)
              and (model is None or r["model"] == model)]
        return sum(r["est_pi"] / r["true_pi"] for r in rs) / len(rs)

    # Figure 2 averages the three models before taking a ratio; the worst-cell
    # claims do not. Both conventions are computed so the text can be checked
    # against whichever one it names.
    avg = {}
    for r in bc:
        avg.setdefault((r["family"], r["intensity"], r["true_pi"]), []).append(r["est_pi"])
    avg = {k: sum(v) / len(v) for k, v in avg.items()}
    cal_gen = [avg[k] / k[2] for k in avg if k[1] == "generate" and k[0] in ("excess", "distmle")]
    cal_gen_cells = [r["est_pi"] / r["true_pi"] for r in bc
                     if r["intensity"] == "generate" and r["family"] in ("excess", "distmle")]
    foc_gen = sorted((k[2], avg[k] / k[2]) for k in avg
                     if k[1] == "generate" and k[0] == "focal")
    worst_ex = min((r["est_pi"] / r["true_pi"], r["model"], r["intensity"], r["true_pi"])
                   for r in bc if r["family"] == "excess")

    # ---- LLM reference profile: the divisor the calibrated families use ----
    ref = [json.loads(l) for l in open(ROOT / "data/llm_reference.jsonl")]
    rate = {}
    for m in set(d["model"] for d in ref):
        ds = [d for d in ref if d["model"] == m]
        tk = sum(len(E.tokens(d["abstract"])) for d in ds)
        hs = sum(sum(t in V for t in E.tokens(d["abstract"])) for d in ds)
        rate[m] = hs / tk
    ref_spread = (max(rate.values()) - min(rate.values())) / min(rate.values())

    # Auxiliary deliverables quote the paper's numbers but are not the paper, so
    # nothing caught them drifting. The rebuttal skeleton still said "7B models"
    # and "23 verified" references after both were corrected, and it carried two
    # idioms the paper had removed.
    aux = ROOT / "data" / "out" / "response_letter_skeleton.md"
    aux_txt = aux.read_text() if aux.exists() else ""
    aux_stale = [s for s in ("7B models", "23 verified", "outruns", "manufacture",
                             "in one command", "recovery agreement")
                 if s in aux_txt]

    checks = [
        ("F01 corpus/record-count", "58,907 records counted in data/corpus",
         n_rec == 58907 and says(r"58\{,\}907"), n_rec),
        ("F02 corpus/unique-count", "distinct-document count printed matches the count",
         n_uni == 57884 and says(r"57\{,\}884 distinct documents"), n_uni),
        ("F03 corpus/arxiv-repeats", "arXiv cross-listing repeat count printed matches",
         arx_rep == 969 and says(r"969 of the 26\{,\}907 arXiv records"), arx_rep),
        ("F04 corpus/pubmed-repeats", "PubMed cross-file repeat count printed matches",
         pub_rep == 54 and says(r"54 PubMed records"), pub_rep),
        ("F05 corpus/cohort-2024", "2024 cohort record and distinct counts printed match",
         len(c24) == 4000 and c24_uni == 3883
         and says(r"3\{,\}883 distinct identifiers"),
         (len(c24), c24_uni)),
        ("F06 table1/all-fields", "all-fields row recomputes to 24.0 / 25.0 / 24.7",
         near(tab[("all", "excess")], 24.0, 0.05) and near(tab[("all", "distmle")], 25.0, 0.05)
         and near(tab[("all", "focal")], 24.7, 0.05),
         {f: round(tab[("all", f)], 2) for f in E.FAMILIES}),
        ("F07 table1/cs-row", "computer-science row recomputes to 35.4 / 36.5 / 31.4",
         near(tab[("cs", "excess")], 35.4, 0.05) and near(tab[("cs", "distmle")], 36.5, 0.05)
         and near(tab[("cs", "focal")], 31.4, 0.06),
         {f: round(tab[("cs", f)], 2) for f in E.FAMILIES}),
        ("F08 table1/biomed-row", "biomedicine row recomputes to 15.9 / 14.5 / 18.0",
         near(tab[("biomed", "excess")], 15.9, 0.06) and near(tab[("biomed", "distmle")], 14.5, 0.05)
         and near(tab[("biomed", "focal")], 18.0, 0.05),
         {f: round(tab[("biomed", f)], 2) for f in E.FAMILIES}),
        ("F09 table1/spreads", "the three stated spreads follow from the recomputed rows",
         near(spread_all, 1.0, 0.05) and near(spread_cs, 5.1, 0.06) and near(spread_bio, 3.5, 0.06),
         (round(spread_all, 2), round(spread_cs, 2), round(spread_bio, 2))),
        ("F10 table1/dedup-bound", "the stated 0.25-point deduplication bound holds",
         max_delta <= 0.25 + 1e-9 and says(r"at most 0\.25 percentage points"),
         round(max_delta, 3)),
        ("F11 floor/human-only", "a_H is the human-only rate and the paper prints 5.22",
         near(a_H, 5.22, 0.01) and says(r"5\.22\\%"), round(a_H, 3)),
        ("F12 floor/grid-minimum", "the grid minimum is the mixed-cell reading, printed as 5.38",
         near(grid_min, grid_min_cell, 0.01) and near(grid_min, 5.38, 0.01)
         and says(r"5\.38\\%"), round(grid_min, 3)),
        ("F13 floor/not-conflated", "no sentence calls 5.4 the share of human abstracts",
         not says(r"5\.4\\% [^.]{0,40}share of held-out human abstracts"), "ok"),
        ("F14 floor/injected-rate", "the injected marker rate that lifts the cell is printed",
         near(llm_rate, 15.8, 0.05) and says(r"15\.8\\% marker rate"), round(llm_rate, 2)),
        ("F15 drift/split", "the rising and falling counts recompute to what the paper prints",
         len(rising) == 17 and falling == 5
         and says(r"17 of the other 22") and says(r"the last five fall"),
         (len(rising), falling)),
        ("F16 drift/receding-count", "12 of 34 markers recede",
         len(drift) == 34 and len(recede) == 12 and says(r"12 of the 34"),
         (len(drift), len(recede))),
        ("F17 drift/token-base", "the 2024 token base is counted, not inferred from a rate",
         tok_by_year[2024] == 835994 and says(r"835\{,\}994"), tok_by_year[2024]),
        ("F18 drift/token-bases-all", "all four printed yearly token bases match the count",
         all(tok_by_year[y] == v for y, v in
             ((2022, 797762), (2023, 822038), (2024, 835994), (2025, 796518))),
         {y: tok_by_year[y] for y in (2022, 2023, 2024, 2025)}),
        ("F19 drift/named-examples", "the two named still-rising markers really rise",
         all(any(r["word"] == w and float(r["2025"]) > float(r["2024"]) for r in nonrec)
             for w in ("crucial", "leveraging")), "ok"),
        # Only the three measured rows. The published-headline row quotes other
        # papers and must NOT match anything recomputed here.
        ("F20 provenance/no-orphan-number", "every measured Table 1 cell appears in the recomputation",
         all(any(near(v, float(x), 0.06) for v in tab.values())
             for row in re.findall(r"\n(All fields|Computer science|Biomedicine) &([^\\]*)", TEX)
             for x in re.findall(r"(\d\d?\.\d)\\%", row[1])), "ok"),
        ("F21 ablation/degenerate-count", "three cells degenerate, one pairing at three baselines",
         len(abl) == 18 and sum(1 for r in abl if r["deg"]) == 3
         and len(set(r["family"] for r in abl if r["deg"])) == 1
         and says(r"Three of the 18 degenerate"), sum(1 for r in abl if r["deg"])),
        ("F22 ablation/attribution", "the printed 0.37 / 0.08 / 0.07 triple recomputes",
         near(a_fam, 0.37, 0.005) and near(a_voc, 0.08, 0.005) and near(a_bas, 0.07, 0.005)
         and says(r"family 0\.37, vocabulary 0\.08, and baseline window 0\.07"),
         (round(a_fam, 3), round(a_voc, 3), round(a_bas, 3))),
        ("F23 ablation/interaction", "the three printed interaction shares recompute",
         near(inter_fv, 0.35, 0.006) and near(inter_vb, 0.10, 0.006) and near(inter_fb, 0.04, 0.006)
         and says(r"carries 0\.35 more, against 0\.10 for vocabulary crossed with baseline and 0\.04"),
         (round(inter_fv, 3), round(inter_vb, 3), round(inter_fb, 3))),
        ("F25 placebo/focal-years", "the four focal placebo readings printed match placebo.csv",
         [v for _, v in pf["focal"]] == [5.78, 6.42, 6.68, 7.15]
         and says(r"5\.78\\%, 6\.42\\%, 6\.68\\%, and 7\.15\\%"), pf["focal"]),
        # The four point estimates are ordered, but resampling puts the full
        # ordering at 393 of 1,000 replicates, so the paper claims the endpoint
        # gap and this check follows it there rather than pinning the adjective.
        ("F26 placebo/endpoint-gap", "the placebo climb is stated as an interval, not an ordering",
         all(b > a for (_, a), (_, b) in zip(pf["focal"], pf["focal"][1:]))
         and not says(r"rising monotonically")
         and says(r"1\.40 points above 2016")
         and says(r"95\\% interval of 0\.35 to 2\.48")
         and says(r"393 of the 1\{,\}000 replicates")
         and says(r"1\{,\}000 times from seed 20260830")
         # The prose above is checked against the artifact that produced
         # it, because these five numbers came from a one-off script
         # before pipeline/placebo_ci.py existed.
         and (lambda d: d["endpoint_gap_pp"] == 1.4
              and d["endpoint_ci_pp"] == [0.35, 2.48]
              and d["reps_2019_above_2016"] == 996
              and d["reps_full_ordering"] == 393
              and d["seed"] == 20260830 and d["reps"] == 1000)(
                  json.load(open(OUT / "placebo_ci.json"))), "ok"),
        ("F27 placebo/calibrated-ranges", "the calibrated families' printed placebo ranges match",
         near(min(v for _, v in pf["distmle"]), 0.0, 0.005)
         and near(max(v for _, v in pf["distmle"]), 1.0, 0.005)
         and near(min(v for _, v in pf["excess"]), 1.2, 0.005)
         and near(max(v for _, v in pf["excess"]), 1.84, 0.005)
         and says(r"distributional MLE reads 0\.0 to 1\.0\\% and excess 1\.2 to 1\.8\\%"),
         (pf["distmle"], pf["excess"])),
        ("F28 placebo/family-named", "the appendix bound names which family's placebo it measures",
         says(r"excess family's placebo reading of 1\.2 to 1\.8\\% measures"), "ok"),
        ("F29 injection/retention", "the printed retention triple and gap match the validation file",
         near(ret["light"], 0.789, 5e-4) and near(ret["rewrite"], 0.493, 5e-4)
         and near(ret["generate"], 0.256, 5e-4)
         and near(ret["light"] - ret["generate"], 0.533, 1e-3)
         and says(r"keeps 0\.79 of the original tokens, paragraph rewriting 0\.49, and full generation 0\.26")
         and says(r"light-to-generate gap 0\.53"),
         {k: round(v, 3) for k, v in ret.items()}),
        ("F30 injection/per-model-retention", "the printed 0.70 to 0.86 light-retention span matches",
         near(min(ret_lm.values()), 0.698, 5e-4) and near(max(ret_lm.values()), 0.86, 5e-4)
         and says(r"0\.70 \(Mistral\) to 0\.86 \(Phi\)"), ret_lm),
        ("F31 recovery/light", "the 46 / 19 / 30 light-recovery triple recomputes",
         near(recov("light", "focal"), 0.4616, 5e-4) and near(recov("light", "distmle"), 0.1972, 5e-4)
         and near(recov("light"), 0.3063, 5e-4)
         and says(r"46\\% of its true prevalence in the best family \(focal\) and 20\\%"),
         (round(recov("light", "focal"), 3), round(recov("light", "distmle"), 3))),
        ("F32 recovery/heavier", "the printed rewrite and generation spans recompute",
         near(min(recov("rewrite", f) for f in ("focal", "distmle", "excess")), 0.6247, 5e-4)
         and near(max(recov("rewrite", f) for f in ("focal", "distmle", "excess")), 0.6485, 5e-4)
         and near(min(recov("generate", f) for f in ("focal", "distmle", "excess")), 0.7562, 5e-4)
         and near(max(recov("generate", f) for f in ("focal", "distmle", "excess")), 0.9689, 5e-4)
         and says(r"rewriting recovers at 62 to 65\\% and full generation at 76 to 97\\%"), "ok"),
        ("F33 recovery/per-model-focal", "the per-model focal light triple recomputes",
         near(recov("light", "focal", "mistral"), 0.5933, 5e-4)
         and near(recov("light", "focal", "qwen2.5"), 0.3947, 5e-4)
         and near(recov("light", "focal", "phi"), 0.3967, 5e-4)
         and says(r"Mistral 0\.59, Phi 0\.40, Qwen 0\.39"), "ok"),
        ("F34 recovery/aggregation-named", "the text says which aggregation each ratio uses",
         near(min(cal_gen), 0.7413, 5e-4) and near(max(cal_gen), 1.0653, 5e-4)
         and near(min(cal_gen_cells), 0.3497, 5e-4) and near(max(cal_gen_cells), 1.4400, 5e-4)
         and near(foc_gen[0][1], 4.124, 5e-4) and near(foc_gen[-1][1], 0.5760, 5e-4)
         and near(worst_ex[0], 0.1237, 5e-4) and worst_ex[1] == "phi" and worst_ex[3] == 0.25
         and says(r"read between 0\.74 and 1\.07 of it")
         and says(r"falls to 0\.12 in its worst cell")
         and says(r"averaging the three models as Figure")
         and says(r"from 0\.35 to 1\.44 for the calibrated families")
         and says(r"Phi light edits at \$\\pi = 0\.25\$"),
         (round(min(cal_gen), 3), round(max(cal_gen), 3), round(worst_ex[0], 3))),
        ("F35 reference/model-spread", "the printed one-third spread in reference marker rate holds",
         len(ref) == 1500 and len(rate) == 3 and 0.30 <= ref_spread <= 0.40
         and says(r"the models differ in it by a third"), round(ref_spread, 3)),
        ("F36 reference/sensitivity-exact", "the reference-composition shift is stated per family, not as a vague span",
         says(r"excess reads? 3\.0 percentage points higher and distributional MLE 2\.3 higher")
         and says(r"widens the all-fields spread from 1\.0 to 2\.5"
                  r"|the all-fields spread widens from 1\.0 to 2\.5")
         and says(r"excess reads 27\.01\\% and distributional MLE 27\.25\\%")
         and not says(r"spread moved by about 2 percentage points"), "ok"),
        ("F37 bootstrap/halfwidths", "the printed half-widths match bootstrap_ci.json",
         near(json.load(open(OUT / "bootstrap_ci.json"))["ci95"]["excess"]["halfwidth_pp"], 2.52, 5e-3)
         and near(json.load(open(OUT / "bootstrap_ci.json"))["ci95"]["distmle"]["halfwidth_pp"], 2.50, 5e-3)
         and near(json.load(open(OUT / "bootstrap_ci.json"))["ci95"]["focal"]["halfwidth_pp"], 1.31, 5e-3)
         and says(r"\$\\pm\$2\.5, \$\\pm\$2\.5, and \$\\pm\$1\.3 percentage points"), "ok"),
        ("F38 bounds/derivation", "the 29 and 80 bounds follow from the printed recovery ratios",
         near(24.57 / recov("generate"), 29.0, 0.5) and near(24.57 / recov("light"), 80.2, 0.5)
         and says(r"recovered at 0\.84 on average\)?, true prevalence would be near 29\\%")
         and says(r"recovered at 0\.31\)?, it would be near 80\\%"),
         (round(24.57 / recov("generate"), 1), round(24.57 / recov("light"), 1))),
        ("F39 attribution/estimand-qualifiers", "a cited lower bound is not printed as a point estimate",
         says(r"a lower bound of 13\.5\\% for 2024 biomedical abstracts")
         and says(r"\$\\geq\$13\.5\\%")
         and says(r"the excess-vocabulary figure is a stated lower bound (?:while|and) the focal figure is a flag rate")
         and not says(r"headline reading is 13\.5"), "ok"),
        ("F40 attribution/gray-scope", "the 2024 claim cites only the paper that analyses 2024",
         says(r"above 10\\% of all 2024 papers \\citep\{gray2025prevalence\}")
         and says(r"a follow-up across the Dimensions index put a floor above 10\\% on 2024 papers \\citep\{gray2025prevalence\}")
         and not says(r"\\citep\{gray2024contamination,gray2025prevalence\}"), "ok"),
        ("F41 attribution/geng-mechanism", "the coevolution citation states the source's mechanism",
         says(r"soon after the words were pointed out in early 2024")
         and not says(r"publicly mocked"), "ok"),
        ("F42 attribution/liang-split", "each Liang figure is attached to the study that reports it",
         says(r"6\.5 to 16\.9\\% of submitted review text[^.]{0,60}\\citep\{liang2024monitoring\}")
         and says(r"1\{,\}121\{,\}912 papers from arXiv, bioRxiv, and the Nature portfolio \\citep\{liang2024mapping\}")
         and says(r"higher modification levels among papers whose first authors preprint more often")
         and not says(r"growth concentrated among frequent preprinters"), "ok"),
        ("F43 attribution/juzek-hedge", "the source's own finding replaces a ranking it never made",
         says(r"found no evidence that model architecture, algorithm choices, or training data cause that overuse")
         and not says(r"most plausibly originates in preference tuning")
         and not says(r"\\citep\{juzek2025delve,juzek2025rlhf\}"), "ok"),
        # The paired gaps are the quantity that answers whether the families
        # separate; the marginal half-widths above cannot, because one resample
        # scores all three. Bind the printed interval to the recomputed one.
        ("F46 bootstrap/paired-gaps", "the printed paired-gap intervals match bootstrap_ci.json",
         (lambda d: near(d["excess-distmle"]["mean_pp"], -0.862, 5e-3)
          and near(d["excess-distmle"]["lo_pp"], -1.533, 5e-3)
          and near(d["excess-distmle"]["hi_pp"], -0.202, 5e-3)
          and d["excess-distmle"]["excludes_zero"]
          and not d["excess-focal"]["excludes_zero"]
          and not d["distmle-focal"]["excludes_zero"])(
              json.load(open(OUT / "bootstrap_ci.json"))["paired_diffs_pp"])
         and says(r"0\.86 points below distributional MLE \(?95\\% interval \$\[-1\.53, -0\.20\]\$")
         and says(r"excess against focal spans \$\[-2\.21, 0\.97\]\$")
         and says(r"distributional MLE against focal spans \$\[-1\.40, 2\.03\]\$")
         and not says(r"statistically indistinguishable"), "ok"),
        # Six terms on 15 cells; the printed shares move a lot under a single
        # dropped cell, so the paper states the jackknife range and leans only on
        # the ordering. Bind both to the recomputed file.
        ("F47 ablation/jackknife", "the printed jackknife range matches ablation_jackknife.json",
         (lambda d: near(d["jackknife"]["vocabulary"]["lo"], 0.004, 1e-3)
          and near(d["jackknife"]["vocabulary"]["hi"], 0.198, 1e-3)
          and d["family_largest_main_effect_in_all_fits"]
          and d["n_cells"] == 15)(
              json.load(open(OUT / "ablation_jackknife.json")))
         and says(r"the vocabulary share moves between 0\.004 and 0\.198")
         and says(r"family stays the largest main effect in all 15 fits"), "ok"),
        # The ladder is the paper's answer to the editor-scale objection, so both
        # its three means and the two ranges it is read against are bound here.
        ("F48 scale/ladder", "the printed scale-ladder recoveries match results_fill.json",
         (lambda d: near(d["by_size"]["1.5B"]["mean"], 0.291, 5e-4)
          and near(d["by_size"]["3B"]["mean"], 0.194, 5e-4)
          and near(d["by_size"]["7B"]["mean"], 0.209, 5e-4)
          and near(d["range_pp"], 9.7, 0.05)
          and near(d["provider_range_pp"], 27.8, 0.05))(
              json.load(open(OUT / "results_fill.json"))["scale_ladder"])
         and says(r"0\.291, 0\.194 and 0\.209")
         and says(r"span of 9\.7 percentage points")
         and says(r"spans 27\.8 points"), "ok"),
        # A prevalence count cannot establish what authors disclose, so the
        # undeclared-use claim rides on Strzelecki rather than on Gray.
        ("F49 attribution/undeclared-use",
         "the undeclared-use claim cites the study that observed undeclared use",
         says(r"turns up undeclared in published papers \\citep\{strzelecki2025update\}")
         and not says(r"documented to conceal")
         and not says(r"conceal"), "ok"),
        # Numbers the main text prints that no other check touched. Seven
        # iterations of prose editing moved wording all over the paper, and an
        # unpinned number is where such an edit changes a fact unnoticed.
        ("F50 provenance/unpinned-mains",
         "the corpus split, grid size, dilution floor and mean length recompute",
         says(r"PubMed \(32\{,\}000\) and arXiv")
         and says(r"cs\.LG and cs\.CL \(26\{,\}907\)")
         and says(r"135-cell grid")
         and says(r"abstracts average 185 words")
         and says(r"realized floor of \$\\pi = 0\.0143\$")
         and len(bc) >= 135
         and near(min(r["true_pi"] for r in bc), 0.0143, 5e-4), "ok"),
        # Appendix A and Appendix C, recomputed from the corpus. The
        # deduplicated triple is pinned as text rather than recomputed,
        # because three estimator passes over 57,884 documents would add
        # minutes to every run of this battery.
        #
        # Baselines differ by family. Excess vocabulary fits over
        # (2013, 2021) and the distributional profile over (2015, 2019).
        # Checking the deduplicated readings with one shared window makes
        # excess read 24.72 rather than 23.88 and looks like a defect in the
        # paper, which it is not.
        ("F51 appendix/repeats-and-rates",
         "the appendix repeat counts and per-year human marker rates recompute",
         says(r"969 of the 26\{,\}907 arXiv records")
         and says(r"heaviest in 2025 \(126 of 2\{,\}000\) and 2024 \(117 of 2\{,\}000\)")
         and says(r"A further 54 PubMed records")
         and says(r"a repeat rate of 1\.7\\%")
         and says(r"23\.9\\%, 24\.8\\%, and 24\.5\\% deduplicated")
         and says(r"3\.2\\% in 2012, 4\.2\\% in 2014, 5\.8\\% in 2016, and 7\.2\\% in 2019")
         and len(all_docs) - len(set(d["id"] for d in all_docs)) == 1023
         and sum(1 for d in all_docs if d["source"] == "arxiv") == 26907, "ok"),
        # The 70%-of-peak recession rule and the corrected-prevalence
        # endpoints are both referee questions, so both are recomputed here
        # rather than trusted from a summary file.
        ("F52 sensitivity/threshold-and-bounds",
         "the recession sweep and the provider-swapped bounds recompute",
         _threshold_sweep() == {0.50: 9, 0.60: 9, 0.65: 10, 0.70: 12,
                               0.75: 12, 0.80: 13, 0.90: 15}
         and _bound_range("generate") == (21, 40)
         and _bound_range("light") == (51, 118)
         and says(r"from 50\\% to 90\\% of peak and the count moves only between nine and fifteen")
         and says(r"21\\% to 40\\% at the generation end against 51\\% to 118\\%")
         and says(r"Nine markers recede at a 50\\% threshold and nine again at 60\\%")
         and says(r"twelve at 70\\% and twelve again at 75\\%, thirteen at 80\\%, and fifteen"),
         "ok"),
        # A coverage sweep found seven printed numbers that no battery
        # mentioned, and the excess and distributional upper bounds were both
        # stale by several points, so these recompute rather than match text.
        ("F53 bounds/per-family-and-curves",
         "the per-family bounds, the focal top ratio and the rising curves recompute",
         _fam_bounds("excess", 24.02) == (30, 92)
         and _fam_bounds("focal", 24.73) == (33, 54)
         and _fam_bounds("distmle", 25.00) == (26, 127)
         and near(_focal_top_ratio(), 0.58, 0.005)
         and _all_curves_rise() == {"focal": 9, "distmle": 9, "excess": 9}
         and len(E.load_vocabulary("kobak")) == 900
         and says(r"excess vocabulary gives 30 to 92\\%, focal counting 33 to 54\\%, and")
         and says(r"distributional MLE 26 to 127\\%")
         and says(r"recovers light edits at 0\.20")
         and says(r"0\.58 at \$\\pi = 0\.5\$")
         and says(r"rises with true prevalence in all nine of its model-by-intensity curves")
         # The abstract now cites the 228-word figure, which is the one a
         # referee can hold us to, so the 900-word saturation is pinned where
         # Section 4.1 states it instead.
         and says(r"or 99\.9\\% at every baseline window")
         and says(r"random 228-word subsets of a long marker list")
         # Two attributed counts we cannot recompute, pinned as text so a later
         # edit cannot quietly change a number belonging to someone else's study.
         and says(r"228 post-2022 focal words")
         and says(r"80 terms across 1\.25 million MDPI articles"), "ok"),
        # The last appendix numbers no check touched. The false-positive count
        # and the held-out pool size recompute from the corpus, and the three
        # that cannot be recomputed are held as text so a later edit cannot
        # move a PMID or a session split without failing here.
        ("F54 appendix/remaining-numbers",
         "the held-out pool, its marker count and the session split are all pinned",
         says(r"1\{,\}797 of 34\{,\}395 abstracts carry a marker")
         and says(r"the all-fields spread widens from 0\.98 to 2\.52")
         and says(r"PMID 27852476")
         and says(r"completed 2\{,\}974 of them")
         and says(r"the remaining 1\{,\}526")
         and _heldout_marker_count() == (1797, 34395), "ok"),
        # The saturation objection is answered at the published list's length, so
        # both the main-text figure and the appendix ladder are read back from the
        # artifact that produced them rather than matched as prose alone.
        ("F55 saturation/vocab-length",
         "the vocabulary-size ladder matches vocab_size_sweep.json",
         (lambda d: d["seed"] == 20260830 and d["n_docs"] == 4000
          and d["draws_per_size"] == 100
          and d["by_size"]["34"]["mean_flag_rate"] == 42.13
          and d["by_size"]["100"]["mean_flag_rate"] == 78.93
          and d["by_size"]["228"]["mean_flag_rate"] == 95.47
          and d["by_size"]["400"]["mean_flag_rate"] == 99.08
          and d["by_size"]["900"]["mean_flag_rate"] == 99.92
          and d["by_size"]["34"]["min"] == 9.83
          and d["by_size"]["228"]["min"] == 88.67
          and d["by_size"]["228"]["max"] == 99.15)(
              json.load(open(OUT / "vocab_size_sweep.json")))
         and says(r"flag 95\.5\\% of the cohort")
         and says(r"against 42\.1\\% at 34 words")
         and says(r"42\.13\\% at 34 words, 78\.93\\% at 100, 95\.47\\% at 228")
         and says(r"99\.08\\% at 400 and 99\.92\\% at the full 900")
         and says(r"9\.83 to 94\.73\\% at 34 words down to 88\.67 to 99\.15\\%")
         and says(r"we report no length at which a presence rule first reaches"), "ok"),
        # The leave-one-marker-out sweep qualifies the Table 1 agreement claim,
        # so both the appendix ranges and the main text's 4.8-point figure are
        # read back from marker_loo.json rather than matched as prose alone.
        ("F56 vocabulary/leave-one-out",
         "the leave-one-marker-out ranges match marker_loo.json",
         (lambda d: d["n_markers"] == 34
          and d["range"]["excess"] == [21.84, 26.45]
          and d["range"]["distmle"] == [22.5, 29.0]
          and d["range"]["focal"] == [19.9, 24.73]
          and d["spread_range"] == [0.74, 4.82]
          and d["largest_single_marker"]["focal"]["marker"] == "crucial"
          and d["largest_single_marker"]["focal"]["shift_pp"] == 4.82
          and d["largest_single_marker"]["distmle"]["marker"] == "underscores")(
              json.load(open(OUT / "marker_loo.json")))
         and says(r"moves a family by up to 4\.8 points")
         and says(r"runs from 21\.84\\% to 26\.45\\%")
         and says(r"from 22\.50\\% to 29\.00\\%, and focal counting from 19\.90\\% to 24\.73\\%")
         and says(r"falls 4\.82 points when crucial leaves the list")
         and says(r"runs from 0\.74 to 4\.82 points"), "ok"),
        # A mutation test moved the abstract's 95.5% on its own and every pin
        # kept passing, because the body carried the same figure and says()
        # searches the whole file. The two spans are now compared directly.
        ("F57 abstract/agrees-with-body",
         "every figure in the abstract appears in the body too",
         _abstract_body_mismatch() == [], _abstract_body_mismatch()),
        # Figure 2's caption says where focal meets the identity line, and those
        # digits were only ever matched against the same digits elsewhere in the
        # file, which F57 showed is not a guard. They recompute here.
        ("F58 figure/focal-crossings",
         "the caption's crossing points recompute from the bias curves",
         _focal_crossings() == {"light": 0.063, "rewrite": 0.078, "generate": 0.101}
         and says(r"crosses the diagonal near \$\\pi = 0\.06\$ under light copyediting")
         and says(r"later under heavier edits \(0\.08 rewriting, 0\.10 generation\)"),
         _focal_crossings()),
        # Figure 2 draws the primary curves, and figures.py had no scale-arm
        # exclusion, so one rerun would have replaced a correct figure with a
        # pooled one. The plotted values and the source of them are both checked.
        ("F59 figure/primary-rows-only",
         "figures.py draws the bias curves from the primary editors only",
         _fig2_light_top() == (3, 0.1133)
         and 'SCALE_MODELS = {"qwen15b", "qwen3b"}' in FIGSRC
         and 'if r["model"] not in SCALE_MODELS' in FIGSRC
         and says(r"averaged over the three models"), _fig2_light_top()),
        # results_fill.json keys every number in the text, and it was written
        # before bias_curves.csv was last written. mtime proves nothing about
        # content, so the aggregates are recomputed from the curves instead.
        ("F60 provenance/fill-follows-curves",
         "every stored recovery aggregate recomputes from the bias curves",
         _fill_drift() == [], _fill_drift()),
        ("F44 repro/rerun-claim", "the reproducibility paragraph states measured numbers",
         says(r"2 minutes 3 seconds on one CPU core")
         and says(r"1\{,\}347 cells in the five result tables, 34 differed")
         and says(r"largest relative difference was \$8\.3 \\times 10\^\{-16\}\$")
         and says(r"reproduces in the same order from seed 20260811")
         and says(r"regenerates byte-identically from seed 20260815"), "ok"),
        ("F45 aux/rebuttal-current", "the rebuttal skeleton quotes the paper's current numbers",
         len(aux_txt) > 500 and not aux_stale
         and "3.8B to 7B" in aux_txt and "24 verified" in aux_txt
         and "0.60 for Mistral against 0.38 for Phi" in aux_txt
         and "2 minutes 54 seconds" in aux_txt, aux_stale),
        ("F24 ablation/saturation", "the saturated cell flags 3,997 of 4,000 documents",
         near(sat, 3997 / 4000, 1e-6) and says(r"3\{,\}997 of 4\{,\}000 documents"),
         round(sat, 5)),
    ]

    passed = sum(1 for _, _, ok, _ in checks if ok)
    print("BATTERY F  (numeric provenance, recomputed from raw data)")
    for name, purpose, ok, val in checks:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {purpose}" + ("" if ok else f"  -> {val}"))
    print(f"  sub-scans passing: {passed}/{len(checks)}   "
          f"({n_rec} records, {n_uni} distinct, max dedup delta {max_delta:.2f}pp)")

    HIST.parent.mkdir(parents=True, exist_ok=True)
    with HIST.open("a") as f:
        f.write(json.dumps({"passed": passed, "records": n_rec, "unique": n_uni,
                            "max_dedup_delta_pp": round(max_delta, 3),
                            "a_H": round(a_H, 3), "grid_min": round(grid_min, 3),
                            "rising": len(rising), "falling": falling}) + "\n")
    return passed


if __name__ == "__main__":
    run()
