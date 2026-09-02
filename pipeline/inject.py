#!/usr/bin/env python3
"""Injection corpora with known ground truth.

Two subcommands:

  --make-jobs   Sample pre-2020 abstracts (guaranteed human) and emit
                data/inject/jobs.jsonl: one edit job per line,
                {job_id, doc_id, intensity, prompt, abstract}.
                Ship this file to the Kaggle T4 kernel (kaggle_kernel/) or an
                API script; either must append {"job_id", "model", "edited"}
                records to data/inject/edits.jsonl.

  --mix         Build mixtures at known prevalence from edits.jsonl:
                data/inject/mix_{model}_{intensity}_{pi}.jsonl, each a list of
                docs where a pi-share are edited and the rest are held-out
                human abstracts from the same years. Also builds the
                zero-prevalence post-2022 placebo sets and, as a byproduct,
                data/llm_reference.jsonl (full-generation edits) which
                estimators.py uses as the LLM reference profile.

Prompts implement the three intensities from the paper (Section 3.3).
"""
import argparse, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INJ = DATA / "inject"

PROMPTS = {
    "light": ("Copyedit the following scientific abstract. Fix grammar and improve "
              "flow, but preserve every claim, number, and qualifier exactly. "
              "Return only the edited abstract.\n\n<<ABSTRACT>>"),
    "rewrite": ("Rewrite the following scientific abstract in your own words, "
                "restructuring freely while keeping the same findings and numbers. "
                "Return only the rewritten abstract.\n\n<<ABSTRACT>>"),
    "generate": ("Write a scientific abstract (150-250 words) for a paper with this "
                 "title and these keywords. Return only the abstract.\n\n"
                 "Title: <<TITLE>>\nKeywords: <<KEYWORDS>>"),
}
PI_GRID = [0.01, 0.05, 0.10, 0.25, 0.50]


def fill(template, doc, keywords):
    return (template.replace("<<ABSTRACT>>", doc["abstract"])
                    .replace("<<TITLE>>", doc["title"])
                    .replace("<<KEYWORDS>>", keywords))


def load_corpus_years(y0, y1):
    docs = []
    for f in sorted((DATA / "corpus").glob("*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            if y0 <= d["year"] <= y1:
                docs.append(d)
    return docs


def make_jobs(n, seed):
    rng = random.Random(seed)
    pool = load_corpus_years(2010, 2019)
    if len(pool) < n:
        raise SystemExit(f"corpus has only {len(pool)} pre-2020 docs; fetch more first")
    sample = rng.sample(pool, n)
    INJ.mkdir(parents=True, exist_ok=True)
    with open(INJ / "jobs.jsonl", "w") as fh:
        for i, d in enumerate(sample):
            kw = " ".join(d["abstract"].split()[:12])
            for intensity, tpl in PROMPTS.items():
                fh.write(json.dumps({"job_id": f"{i}_{intensity}", "doc_id": d["id"],
                                     "intensity": intensity, "prompt": fill(tpl, d, kw),
                                     "abstract": d["abstract"], "year": d["year"],
                                     "source": d["source"]}) + "\n")
    (INJ / "holdout_ids.json").write_text(json.dumps([d["id"] for d in sample]))
    print(f"wrote {n * len(PROMPTS)} jobs to {INJ/'jobs.jsonl'}")


def mix(seed):
    rng = random.Random(seed)
    # The scale ladder lives in its own file so the 4,500 edits from the three
    # 3.8-7B editors stay separable from the 1.5B and 3B light arms, which run
    # the same 500 light jobs and exist only to test whether recovery moves with
    # editor size. Both files feed the same mixing step.
    edits = {}
    for name in ("edits.jsonl", "edits_scale.jsonl"):
        f = INJ / name
        if not f.exists():
            continue
        for line in open(f):
            e = json.loads(line)
            edits.setdefault((e["model"], e["job_id"].split("_", 1)[1]), []).append(e)
    jobs = {j["job_id"]: j for j in map(json.loads, open(INJ / "jobs.jsonl"))}
    used_ids = set(json.loads((INJ / "holdout_ids.json").read_text()))
    human_pool = [d for d in load_corpus_years(2010, 2019) if d["id"] not in used_ids]

    with open(DATA / "llm_reference.jsonl", "w") as ref:
        for (model, intensity), es in edits.items():
            if intensity == "generate":
                for e in es:
                    ref.write(json.dumps({"abstract": e["edited"], "model": model}) + "\n")

    for (model, intensity), es in sorted(edits.items()):
        for pi in PI_GRID:
            n_edit = len(es)
            n_total = int(n_edit / pi)
            n_human = min(n_total - n_edit, len(human_pool))
            # Seed per cell rather than drawing from one shared stream. With a
            # shared rng, adding an editor changed which human documents landed
            # in every LATER cell, so a robustness arm silently perturbed the
            # primary mixtures and moved the headline light recovery by 0.003.
            # Keying the seed to the cell makes each mixture reproduce on its
            # own, whatever else is in the run.
            cell_rng = random.Random(f"{seed}|{model}|{intensity}|{pi}")
            picked = cell_rng.sample(human_pool, n_human)
            out = INJ / f"mix_{model}_{intensity}_{int(pi*100):02d}.jsonl"
            with open(out, "w") as fh:
                for e in es:
                    j = jobs[e["job_id"]]
                    fh.write(json.dumps({"id": e["job_id"], "year": j["year"],
                                         "source": j["source"], "abstract": e["edited"],
                                         "truth": "llm"}) + "\n")
                for d in picked:
                    fh.write(json.dumps({**d, "truth": "human"}) + "\n")
        print(f"mixed {model}/{intensity}: {len(es)} edits across pi grid")

    placebo = load_corpus_years(2023, 2025)
    with open(INJ / "placebo_post2022.jsonl", "w") as fh:
        for d in placebo:
            fh.write(json.dumps({**d, "truth": "human_post2022_unverified"}) + "\n")
    print(f"placebo set: {len(placebo)} post-2022 docs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-jobs", type=int, metavar="N")
    ap.add_argument("--mix", action="store_true")
    ap.add_argument("--seed", type=int, default=20260811)
    a = ap.parse_args()
    if a.make_jobs:
        make_jobs(a.make_jobs, a.seed)
    elif a.mix:
        mix(a.seed)
    else:
        ap.print_help()
