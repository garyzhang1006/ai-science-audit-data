#!/usr/bin/env python3
"""One command, whole paper: runs every stage of the estimator audit in order,
including the Kaggle GPU round-trip, with no hand steps and no stops.

  python3 oneshot.py            # full run (default sizes, hours of wall-clock)
  python3 oneshot.py --resume   # identical; every stage skips what exists

Stage failures that have a degraded-but-valid continuation (Kobak vocabulary,
Kaggle round-trip) warn and continue; stages whose output is required
(corpus, jobs) abort with the exact command to rerun.
"""
import argparse, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"


def step(name, args, required=True, skip_if=None):
    if skip_if and skip_if():
        print(f"[skip] {name}: output exists", flush=True)
        return True
    print(f"\n===== {name} =====", flush=True)
    r = subprocess.run([sys.executable] + args, cwd=HERE)
    if r.returncode != 0:
        if required:
            raise SystemExit(f"stage '{name}' failed; rerun: python3 {' '.join(args)}")
        print(f"[warn] optional stage '{name}' failed; continuing", flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=500)
    ap.add_argument("--resume", action="store_true", help="alias; all stages resume anyway")
    a = ap.parse_args()

    corpus_done = lambda: len(list((DATA / "corpus").glob("*.done"))) >= 32
    step("corpus fetch", ["fetch_corpus.py", "--per-cell", str(a.per_cell)],
         required=True, skip_if=corpus_done)

    step("kobak vocabulary", ["make_kobak_vocab.py"], required=False,
         skip_if=lambda: (DATA / "kobak" / "excess_words.txt").exists())

    step("injection jobs", ["inject.py", "--make-jobs", str(a.jobs)], required=True,
         skip_if=lambda: (DATA / "inject" / "jobs.jsonl").exists())

    gpu_ok = step("kaggle round-trip (GPU, hours)", ["kaggle_roundtrip.py"],
                  required=False,
                  skip_if=lambda: (DATA / "inject" / "edits.jsonl").exists())

    if (DATA / "inject" / "edits.jsonl").exists():
        step("mixtures", ["inject.py", "--mix"], required=True,
             skip_if=lambda: (DATA / "llm_reference.jsonl").exists())
    else:
        print("[warn] no edits.jsonl: bias curves and distmle will be skipped by analyze",
              flush=True)

    step("audit analysis", ["analyze.py"], required=True)

    out = DATA / "out" / "results_fill.json"
    print(f"\nDONE. Results: {out}")
    if not gpu_ok and not (DATA / "inject" / "edits.jsonl").exists():
        print("NOTE: GPU stage incomplete; rerun 'python3 oneshot.py' after Kaggle "
              "quota resets to fill the injection sections.")


if __name__ == "__main__":
    main()
