#!/usr/bin/env python3
"""Three prevalence-estimator families behind one interface.

Every estimator consumes a list of docs [{year, abstract, ...}] and returns
{"pi": float, "components": {...}}. Components are swappable for the ablation:
  vocabulary: "kobak" (from the cloned repo's word list) | "builtin" | "custom:<path>"
  baseline:   (y0, y1) years used to fit the human counterfactual
  form:       estimator-specific functional form flag

Families:
  excess   -- excess-vocabulary lower bound in the style of Kobak et al. 2024:
              per-word linear counterfactual from the baseline window, summed
              excess usage converted to a document-share lower bound.
  distmle  -- two-component multinomial mixture, pi by 1-D MLE: corpus term
              frequencies = (1-pi) * H + pi * L, H fit on the baseline window,
              L fit on LLM reference text (injected edits once available;
              data/llm_reference.jsonl).
  focal    -- share of documents containing any marker word.

Kobak repo integration: clone https://github.com/berenslab/llm-excess-vocab
into data/kobak/ and the "kobak" vocabulary loads their published excess-word
list; until then "builtin" uses the compact list below.
"""
import json, math, re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BUILTIN_MARKERS = [
    "delve", "delves", "delved", "delving", "pivotal", "showcasing", "showcases",
    "underscore", "underscores", "underscoring", "intricate", "intricacies",
    "meticulous", "meticulously", "commendable", "noteworthy", "multifaceted",
    "leverage", "leveraging", "seamlessly", "groundbreaking", "notably",
    "crucial", "crucially", "elucidate", "elucidates", "boasts", "realm",
    "landscape", "tapestry", "fostering", "garnered", "surpassing", "adeptly",
]

TOKEN = re.compile(r"[a-z]+")


def tokens(text):
    return TOKEN.findall(text.lower())


def load_vocabulary(which):
    if which == "builtin":
        return set(BUILTIN_MARKERS)
    if which == "kobak":
        p = DATA / "kobak" / "excess_words.txt"   # produced from their repo
        if not p.exists():
            raise SystemExit("clone llm-excess-vocab into data/kobak and export "
                             "their word list to data/kobak/excess_words.txt")
        return {w.strip().lower() for w in p.read_text().splitlines() if w.strip()}
    if which.startswith("custom:"):
        return {w.strip().lower() for w in Path(which[7:]).read_text().splitlines() if w.strip()}
    raise ValueError(which)


def word_year_freqs(docs, vocab):
    """per-year: (marker occurrences per word token, doc marker-hit share, n_docs)"""
    out = {}
    by_year = defaultdict(list)
    for d in docs:
        by_year[d["year"]].append(d)
    for y, ds in sorted(by_year.items()):
        tok_total, marker_total, hit_docs = 0, 0, 0
        per_word = Counter()
        for d in ds:
            ts = tokens(d["abstract"])
            tok_total += len(ts)
            hits = [t for t in ts if t in vocab]
            marker_total += len(hits)
            per_word.update(hits)
            if hits:
                hit_docs += 1
        out[y] = {"tok": tok_total, "marker": marker_total, "docs": len(ds),
                  "hit_docs": hit_docs, "per_word": per_word}
    return out


def _linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs) or 1e-12
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def estimate_excess(docs, vocabulary="builtin", baseline=(2013, 2021),
                    target_year=2024, llm_rate=None, **_):
    """Excess marker mass in target_year over a per-word linear counterfactual.
    Converted to a prevalence lower bound by dividing by the marker rate of
    known-LLM text (llm_rate, markers per token; measured from injection edits;
    defaults to the builtin-list rate measured on data/llm_reference.jsonl)."""
    vocab = load_vocabulary(vocabulary)
    fy = word_year_freqs(docs, vocab)
    base_years = [y for y in fy if baseline[0] <= y <= baseline[1]]
    if len(base_years) < 3 or target_year not in fy:
        return {"pi": float("nan"), "components": {"reason": "insufficient years"}}
    excess_mass = 0.0
    for w in vocab:
        xs, ys = [], []
        for y in base_years:
            xs.append(y)
            ys.append(fy[y]["per_word"].get(w, 0) / max(fy[y]["tok"], 1))
        a, b = _linfit(xs, ys)
        cf = max(a + b * target_year, 0.0)
        obs = fy[target_year]["per_word"].get(w, 0) / max(fy[target_year]["tok"], 1)
        excess_mass += max(obs - cf, 0.0)
    if llm_rate is None:
        llm_rate = reference_marker_rate(vocab)
    pi = min(excess_mass / llm_rate, 1.0) if llm_rate else float("nan")
    return {"pi": pi, "components": {"vocabulary": vocabulary, "baseline": baseline,
            "excess_mass": excess_mass, "llm_rate": llm_rate}}


def reference_marker_rate(vocab):
    p = DATA / "llm_reference.jsonl"
    if not p.exists():
        return None
    tok, hit = 0, 0
    for line in open(p):
        ts = tokens(json.loads(line)["abstract"])
        tok += len(ts)
        hit += sum(t in vocab for t in ts)
    return hit / tok if tok else None


def estimate_focal(docs, vocabulary="builtin", target_year=2024, min_hits=1, **_):
    """Share of target-year documents containing >= min_hits marker words."""
    vocab = load_vocabulary(vocabulary)
    ds = [d for d in docs if d["year"] == target_year]
    if not ds:
        return {"pi": float("nan"), "components": {"reason": "no target docs"}}
    flag = sum(1 for d in ds if sum(t in vocab for t in tokens(d["abstract"])) >= min_hits)
    return {"pi": flag / len(ds), "components": {"vocabulary": vocabulary,
            "min_hits": min_hits, "n": len(ds)}}


def estimate_distmle(docs, vocabulary="builtin", baseline=(2015, 2019),
                     target_year=2024, grid=400, **_):
    """1-D MLE for pi in a two-multinomial mixture over the marker vocabulary
    plus an out-of-vocabulary bucket. H from the baseline window, L from
    data/llm_reference.jsonl (required)."""
    vocab = sorted(load_vocabulary(vocabulary))
    idx = {w: i for i, w in enumerate(vocab)}
    K = len(vocab) + 1

    def profile(doc_iter):
        c = [0.0] * K
        for ab in doc_iter:
            for t in tokens(ab):
                c[idx.get(t, K - 1)] += 1
        s = sum(c) or 1.0
        return [(x + 0.5) / (s + 0.5 * K) for x in c]

    H = profile(d["abstract"] for d in docs if baseline[0] <= d["year"] <= baseline[1])
    p = DATA / "llm_reference.jsonl"
    if not p.exists():
        return {"pi": float("nan"), "components": {"reason": "needs data/llm_reference.jsonl"}}
    L = profile(json.loads(l)["abstract"] for l in open(p))
    counts = [0.0] * K
    for d in docs:
        if d["year"] == target_year:
            for t in tokens(d["abstract"]):
                counts[idx.get(t, K - 1)] += 1
    best, best_ll = 0.0, -1e18
    for g in range(grid + 1):
        pi = g / grid
        ll = sum(c * math.log((1 - pi) * h + pi * l + 1e-300)
                 for c, h, l in zip(counts, H, L) if c)
        if ll > best_ll:
            best, best_ll = pi, ll
    return {"pi": best, "components": {"vocabulary": vocabulary, "baseline": baseline,
            "K": K, "ll": best_ll}}


FAMILIES = {"excess": estimate_excess, "distmle": estimate_distmle, "focal": estimate_focal}


def load_corpus(sources=("pubmed", "arxiv")):
    docs = []
    for f in sorted((DATA / "corpus").glob("*.jsonl")):
        if f.stem.split("_")[0] in sources:
            docs += [json.loads(l) for l in open(f)]
    return docs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=FAMILIES, required=True)
    ap.add_argument("--vocabulary", default="builtin")
    ap.add_argument("--target-year", type=int, default=2024)
    a = ap.parse_args()
    docs = load_corpus()
    r = FAMILIES[a.family](docs, vocabulary=a.vocabulary, target_year=a.target_year)
    print(json.dumps(r, indent=2, default=str))
