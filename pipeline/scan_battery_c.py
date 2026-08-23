#!/usr/bin/env python3
"""Battery C: 20 sub-scans over the appendices and the released artifact.

Batteries A and B never open the repo or check that the appendices describe the
code that actually ships. This one does: every appendix claim is matched against
the corresponding source file, and every file the paper promises is checked for
presence in the public artifact tree.
"""
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = Path.home() / "claude" / "ai-science-audit-data"
TEX = (ROOT / "paper.tex").read_text()
OUT = ROOT / "data" / "out"
HIST = OUT / "scan_history_c.jsonl"


def src(rel):
    p = ROOT / rel
    return p.read_text() if p.exists() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    est, fetch, kernel, inject = (src("pipeline/estimators.py"), src("pipeline/fetch_corpus.py"),
                                  src("kaggle_kernel/inject_edit_t4.py"), src("pipeline/inject.py"))
    app = TEX[TEX.find("\\appendix"):]
    repo_files = {p.name for p in REPO.rglob("*")} if REPO.exists() else set()

    subs = [
        ("C01 appA/query-string", "PubMed query in Appendix A matches fetch_corpus.py",
         "hasabstract[text] AND journal article[pt]" in fetch and "hasabstract[text]" in app),
        ("C02 appA/batch-size", "200-identifier paging claim matches code",
         "200" in fetch and "batches of 200" in app),
        ("C03 appA/arxiv-cats", "cs.LG and cs.CL claim matches code",
         '"cs.LG"' in fetch and "cs.CL" in app),
        ("C04 appA/rate-limits", "3 req/s and 1 req/3s claims match code delays",
         "0.35" in fetch and "3.1" in fetch and "3 requests per second" in app),
        ("C05 appA/50-word-filter", "50-word inclusion filter matches code",
         "< 50" in fetch and "under 50 words" in app),
        ("C06 appA/per-cell-target", "2,000-per-cell target matches code default",
         "PER_CELL_DEFAULT = 2000" in fetch and "2{,}000 abstracts" in app),
        ("C07 appB/smoothing", "additive smoothing 0.5 claim matches estimators.py",
         "0.5" in est and re.search(r"smoothing (of )?0\.5", app) is not None),
        ("C08 appB/grid", "likelihood grid 1/400 claim matches code",
         "400" in est and "1/400" in app),
        ("C09 appB/focal-rule", "presence-threshold description matches estimate_focal",
         ">= min_hits" in est and "one or more markers flags a document" in app),
        ("C10 appB/excess-rule", "positive-excess-mass description matches code",
         "max(obs - cf, 0" in est or "_+" in app),
        ("C11 appC/prompt-light", "light prompt in appendix matches inject.py template",
         "Copyedit the following" in app and "Copyedit" in inject),
        ("C12 appC/prompt-generate", "generation prompt matches template",
         "150--250 words" in app and "150" in inject),
        ("C13 appC/decoding", "greedy decoding claim matches kernel",
         "do_sample=False" in kernel and re.search(r"greedy|greedily", app) is not None),
        ("C14 appC/token-cap", "400-token cap matches kernel constant",
         "MAX_NEW = 400" in kernel and "400-token cap" in app),
        ("C15 appC/quantization", "4-bit claim matches kernel config",
         "load_in_4bit=True" in kernel and "4-bit" in app),
        ("C16 appC/probe-check", "20-word probe check matches kernel assertion",
         "> 20" in kernel and "exceed 20 words" in app),
        ("C17 artifact/harness-shipped", "every pipeline script the paper relies on is in the repo",
         {"estimators.py", "analyze.py", "inject.py", "fetch_corpus.py"} <= repo_files),
        ("C18 artifact/measurements-shipped", "all five result CSVs are in the repo",
         {"spread.csv", "ablation.csv", "bias_curves.csv", "placebo.csv", "drift.csv"} <= repo_files),
        ("C19 artifact/edits-shipped", "the 4,500 injected edits ship with the repo",
         "edits.jsonl" in repo_files and "jobs.jsonl" in repo_files),
        ("C20 artifact/url-live", "the URL printed in the paper is the repo that exists",
         "github.com/garyzhang1006/ai-science-audit-data" in TEX and REPO.exists()),
    ]

    passed = sum(1 for _, _, ok in subs if ok)
    print(f"BATTERY C{(' [' + a.label + ']') if a.label else ''}")
    print(f"  sub-scans passing: {passed}/20")
    for n, purpose, ok in subs:
        if not ok:
            print(f"   FAIL {n}: {purpose}")
    prev = None
    if HIST.exists():
        lines = [l for l in HIST.read_text().splitlines() if l.strip()]
        if lines:
            prev = json.loads(lines[-1])
    if prev:
        fixed = set(prev["failures"]) - {n for n, _, ok in subs if not ok}
        if fixed:
            print("  fixed since last run:", sorted(fixed))
    with open(HIST, "a") as fh:
        fh.write(json.dumps({"run": (prev["run"] + 1) if prev else 1, "label": a.label,
                             "passed": passed,
                             "failures": [n for n, _, ok in subs if not ok]}) + "\n")


if __name__ == "__main__":
    main()
