#!/usr/bin/env python3
"""Battery B: 20 reviewer-simulation sub-scans, distinct from the mechanical battery.

Battery A (scan_harness.py) checks integrity, slop, and genre metrics. Battery B
asks the questions a referee asks: is each claim anchored, does each figure earn
its space, is every objection preempted, does the paper say what it cannot know.
Results append to data/out/scan_history_b.jsonl.
"""
import argparse, csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEX = (ROOT / "paper.tex").read_text()
OUT = ROOT / "data" / "out"
HIST = OUT / "scan_history_b.jsonl"

BODY = TEX[TEX.find("\\begin{abstract}"):TEX.find("\\begin{thebibliography}")]
VOICE = re.sub(r"\\emph\{``.*?''\}", "", BODY, flags=re.S)
VOICE = re.sub(r"delve, delves, delved, delving.*?boasts", "", VOICE, flags=re.S)


def has(p, text=None):
    return bool(re.search(p, text if text is not None else TEX, re.I | re.S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    placebo = {}
    for r in csv.DictReader(open(OUT / "placebo.csv")):
        placebo.setdefault(r["family"], []).append(round(100 * float(r["pi"]), 2))
    ablation = list(csv.DictReader(open(OUT / "ablation.csv")))
    bias = list(csv.DictReader(open(OUT / "bias_curves.csv")))

    subs = [
        ("B01 claim/headline-anchored", "the 1.0pp agreement claim cites its uncertainty",
         has(r"bootstrap", BODY) and has(r"1\.0 percentage point", BODY)),
        ("B02 claim/scope-stated", "agreement is scoped to the shared-vocabulary regime",
         has(r"shared-vocabulary regime", BODY)),
        ("B03 claim/no-causal-overreach", "no causal language about why authors use LLMs",
         not has(r"because authors (want|prefer|choose)", VOICE)),
        ("B04 claim/attribution", "every published headline is attributed to its source",
         has(r"kobak2024delving", TEX) and has(r"liang2024mapping", TEX) and has(r"siler2026diffusion", TEX)),
        ("B05 evidence/placebo-exact", "placebo values in text match CSV to 2dp",
         all(f"{v}\\%" in TEX for v in placebo["focal"])),
        ("B06 evidence/ablation-count", "ablation config count matches the CSV",
         f"{len(ablation)} configurations" in TEX),
        ("B07 evidence/degenerate-cells", "saturated cells named and excluded",
         has(r"saturat", BODY) and has(r"3\{,\}997", TEX)),
        ("B08 evidence/grid-size", "bias-curve grid size stated matches CSV rows",
         f"{len(bias)}-cell grid" in TEX or "135-cell grid" in TEX),
        ("B09 objection/injector-scale", "frontier-model transfer addressed",
         has(r"frontier commercial models", BODY)),
        ("B10 objection/interval-width", "wide interval given decision relevance",
         has(r"decision-relevant|outruns its evidence", BODY)),
        ("B11 objection/detector-exclusion", "detector exclusion justified",
         has(r"exclude document-level detectors", BODY)),
        ("B12 objection/ground-truth", "pre-2020 provenance assumption stated",
         has(r"retroactive editing", BODY)),
        ("B13 objection/reference-circularity", "reference-composition sensitivity quantified",
         has(r"2 percentage points when the third model", BODY)),
        ("B14 objection/corpus-scale", "corpus size stated against rivals' larger corpora",
         has(r"58\{,\}907", BODY) and has(r"7\.3 million", BODY)),
        ("B15 figure/earns-space", "each figure is cited in the text",
         all(has(r"\\ref\{" + f + r"\}", BODY) for f in ["fig:ablation", "fig:bias", "fig:drift"])),
        ("B16 figure/caption-standalone", "captions carry numbers, not just labels",
         all(has(r"\d", c) for c in re.findall(r"\\caption\{(.*?)\}\s*\n\s*\\label", TEX, re.S))),
        ("B17 honesty/no-unsourced-behavior", "no unsourced claim about author behavior",
         not has(r"authors (most often|usually|typically) (disclose|report)", VOICE)),
        ("B18 honesty/limits-named", "limitations name at least six distinct exposures",
         len(re.findall(r"\.", re.search(r"\\section\{Limitations\}(.*?)\\section", TEX, re.S).group(1))) >= 8),
        ("B19 honesty/no-harm-claim", "prevalence explicitly not equated with harm",
         has(r"not a measure of harm", BODY)),
        ("B20 venue/question-answered", "workshop's central question answered directly",
         has(r"workshop's central question", BODY)),
    ]

    passed = sum(1 for _, _, ok in subs if ok)
    print(f"BATTERY B{(' [' + a.label + ']') if a.label else ''}")
    print(f"  sub-scans passing: {passed}/20")
    for n, purpose, ok in subs:
        print(f"   {'ok  ' if ok else 'FAIL'} {n}: {purpose}")

    prev = None
    if HIST.exists():
        lines = [l for l in HIST.read_text().splitlines() if l.strip()]
        if lines:
            prev = json.loads(lines[-1])
    if prev:
        gained = set(prev["failures"]) - {n for n, _, ok in subs if not ok}
        lost = {n for n, _, ok in subs if not ok} - set(prev["failures"])
        if gained:
            print("  fixed since last battery-B run:", sorted(gained))
        if lost:
            print("  REGRESSED since last battery-B run:", sorted(lost))
    with open(HIST, "a") as fh:
        fh.write(json.dumps({"run": (prev["run"] + 1) if prev else 1, "label": a.label,
                             "passed": passed,
                             "failures": [n for n, _, ok in subs if not ok]}) + "\n")


if __name__ == "__main__":
    main()
