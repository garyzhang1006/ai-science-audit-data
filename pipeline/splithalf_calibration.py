#!/usr/bin/env python3
"""Cost of calibrating the LLM reference profile on text the estimators later score.

The excess and distributional families divide marker mass by the marker rate of
known-LLM text, and we measure that rate on the full-generation edits, which are
the same documents that enter the generate mixtures. The calibration therefore
sees the text it is scored against.

This script splits the 500 source abstracts by a hash of their identifier,
rebuilds the reference profile from the generate edits of one half, and rescores
the stored generate mixtures after dropping every LLM document from the
calibration half. No text is generated and no model runs, so this is a rescoring
of files already on disk. Writes data/out/splithalf.json. Pure CPU, seconds.
"""
import csv, hashlib, json
from pathlib import Path

import estimators as E

ROOT = Path(__file__).resolve().parent.parent
INJ = ROOT / "data" / "inject"
OUT = ROOT / "data" / "out"
SCALE = {"qwen15b", "qwen3b"}
PI_GRID = (0.01, 0.05, 0.10, 0.25, 0.50)


def half(doc_id):
    """Deterministic split of the source abstracts, half A calibrates."""
    return "A" if hashlib.md5(doc_id.encode()).hexdigest()[0] in "01234567" else "B"


def main():
    jobs = {j["job_id"]: j for j in map(json.loads, open(INJ / "jobs.jsonl"))}
    gen = [json.loads(l) for l in open(INJ / "edits.jsonl")
           if json.loads(l)["job_id"].endswith("_generate")]
    calib = [e for e in gen if half(jobs[e["job_id"]]["doc_id"]) == "A"]
    evalset = {e["job_id"] for e in gen if half(jobs[e["job_id"]]["doc_id"]) == "B"}
    vocab = E.load_vocabulary("builtin")

    tok = hit = 0
    for e in calib:
        ts = E.tokens(e["edited"])
        tok += len(ts)
        hit += sum(t in vocab for t in ts)
    rate_half = hit / tok
    rate_full = E.reference_marker_rate(vocab)

    ratios = {"excess": [], "distmle": [], "excess_full": [], "distmle_full": []}
    for model in sorted({e["model"] for e in gen} - SCALE):
        for pi in PI_GRID:
            if pi < 0.10:
                continue
            f = INJ / f"mix_{model}_generate_{str(pi)[2:].ljust(2,'0')}.jsonl"
            if not f.exists():
                continue
            docs, kept, total = [], 0, 0
            for line in open(f):
                d = json.loads(line)
                if d["truth"] == "llm":
                    total += 1
                    if d["id"] not in evalset:
                        continue
                    kept += 1
                docs.append({"id": d["id"], "year": 2024, "abstract": d["abstract"],
                             "source": d["source"]})
            true_pi = kept / len(docs)
            ratios["excess"].append(
                E.estimate_excess(_years(docs), llm_rate=rate_half)["pi"] / true_pi)
            ratios["excess_full"].append(
                E.estimate_excess(_years(docs), llm_rate=rate_full)["pi"] / true_pi)
            ratios["distmle"].append(
                _distmle_with(docs, [e["edited"] for e in calib], vocab) / true_pi)
            ratios["distmle_full"].append(
                _distmle_with(docs, [e["edited"] for e in gen], vocab) / true_pi)
    res = {"calib_edits": len(calib), "eval_edits": len(evalset),
           "ref_rate_half": rate_half, "ref_rate_full": rate_full,
           **{f"{k}_recovery": round(sum(v) / len(v), 3) for k, v in ratios.items()}}
    json.dump(res, open(OUT / "splithalf.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def _years(docs):
    """Excess vocabulary needs baseline years, so we append the human corpus."""
    base = [d for d in E.load_corpus() if 2013 <= d["year"] <= 2021]
    return base + docs


def _distmle_with(docs, ref_abstracts, vocab):
    """estimate_distmle reads the reference from disk, so we inline its profile."""
    import math
    V = sorted(vocab)
    idx = {w: i for i, w in enumerate(V)}
    K = len(V) + 1

    def profile(it):
        c = [0.0] * K
        for ab in it:
            for t in E.tokens(ab):
                c[idx.get(t, K - 1)] += 1
        s = sum(c) or 1.0
        return [(x + 0.5) / (s + 0.5 * K) for x in c]

    base = [d for d in E.load_corpus() if 2015 <= d["year"] <= 2019]
    H = profile(d["abstract"] for d in base)
    L = profile(ref_abstracts)
    counts = [0.0] * K
    for d in docs:
        for t in E.tokens(d["abstract"]):
            counts[idx.get(t, K - 1)] += 1
    best, best_ll = 0.0, -1e18
    for g in range(401):
        pi = g / 400
        ll = sum(c * math.log((1 - pi) * h + pi * l + 1e-300)
                 for c, h, l in zip(counts, H, L) if c)
        if ll > best_ll:
            best, best_ll = pi, ll
    return best


if __name__ == "__main__":
    main()
