#!/usr/bin/env python3
"""Validate the intensity labels against the edits themselves.

The paper's recovery ratios are indexed by edit intensity (light, rewrite,
generate), and every claim about undercounting light editing assumes the models
obeyed those instructions. Nothing in the paper checks that. This measures how
much of the original survives each edit, so the labels stand on evidence rather
than on the prompt text.

For each (job, model) pair we compute, against the original abstract:
  jaccard   -- token-set overlap, insensitive to reordering
  retention -- share of the original's content tokens still present
  len_ratio -- edited length / original length

Output: data/out/intensity_validation.json
"""
import json, re
from collections import defaultdict
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent.parent
INJ = ROOT / "data" / "inject"
OUT = ROOT / "data" / "out"

STOP = set("""the a an and or but of to in for on with as by at from is are was were be been
this that these those it its their his her they we our you your which who whom whose not no
than then so such can could may might will would should have has had do does did""".split())


def toks(s):
    return [w for w in re.findall(r"[a-z']+", s.lower()) if w not in STOP and len(w) > 2]


def main():
    jobs = {j["job_id"]: j for j in map(json.loads, open(INJ / "jobs.jsonl"))}
    rows = defaultdict(list)
    n_scored = 0
    edit_lines = []
    for name in ("edits.jsonl", "edits_scale.jsonl"):
        f = INJ / name
        if f.exists():
            edit_lines += open(f).readlines()
    for line in edit_lines:
        e = json.loads(line)
        j = jobs.get(e["job_id"])
        if not j:
            continue
        o, d = toks(j["abstract"]), toks(e["edited"])
        if not o or not d:
            continue
        so, sd = set(o), set(d)
        inter = len(so & sd)
        rows[(j["intensity"], e["model"])].append(
            (inter / len(so | sd), inter / len(so), len(d) / len(o)))
        n_scored += 1

    out = {"n_scored": n_scored, "by_intensity": {}, "by_intensity_model": {}}
    per_int = defaultdict(list)
    for (inten, model), v in sorted(rows.items()):
        jac = [x[0] for x in v]; ret = [x[1] for x in v]; ln = [x[2] for x in v]
        out["by_intensity_model"][f"{inten}/{model}"] = {
            "n": len(v), "jaccard": round(st.mean(jac), 3),
            "retention": round(st.mean(ret), 3), "len_ratio": round(st.mean(ln), 3)}
        per_int[inten] += v
    for inten, v in per_int.items():
        jac = [x[0] for x in v]; ret = [x[1] for x in v]; ln = [x[2] for x in v]
        out["by_intensity"][inten] = {
            "n": len(v),
            "jaccard_mean": round(st.mean(jac), 3), "jaccard_sd": round(st.pstdev(jac), 3),
            "retention_mean": round(st.mean(ret), 3), "retention_sd": round(st.pstdev(ret), 3),
            "len_ratio_mean": round(st.mean(ln), 3)}

    order = ["light", "rewrite", "generate"]
    present = [i for i in order if i in out["by_intensity"]]
    rets = [out["by_intensity"][i]["retention_mean"] for i in present]
    out["monotone_retention"] = all(rets[k] > rets[k + 1] for k in range(len(rets) - 1))
    out["separation_light_generate"] = (round(rets[0] - rets[-1], 3) if len(rets) > 1 else None)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "intensity_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
