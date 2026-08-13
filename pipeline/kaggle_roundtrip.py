#!/usr/bin/env python3
"""Automated Kaggle round-trip for the injection edits (no hand steps).

1. Packages data/inject/jobs.jsonl as the private dataset
   YOUR_KAGGLE_USERNAME/estimator-audit-jobs (create or version).
2. Pushes kaggle_kernel/ with --accelerator NvidiaTeslaT4 (T4, never P100).
3. Polls kernel status every 5 minutes until complete/error (T4 run is hours;
   Kaggle caps sessions at 12 h, and the kernel is resumable, so on 'error'
   with partial output we download what exists and re-push automatically, up
   to --max-rounds times).
4. Downloads edits.jsonl into data/inject/.

Requires the local Kaggle CLI + token (verified: CLI 2.2.4, YOUR_KAGGLE_USERNAME).
Uses subprocess lists throughout, never shell strings.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INJ = ROOT / "data" / "inject"
KERNEL_DIR = ROOT / "kaggle_kernel"
DATASET = "YOUR_KAGGLE_USERNAME/estimator-audit-jobs"
KERNEL = "YOUR_KAGGLE_USERNAME/estimator-audit-inject"


def run(args, **kw):
    print("+", " ".join(args), flush=True)
    return subprocess.run(args, capture_output=True, text=True, timeout=1800, **kw)


def push_dataset():
    stage = INJ / "kaggle_dataset"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "jobs.jsonl").write_bytes((INJ / "jobs.jsonl").read_bytes())
    meta = {"title": "estimator-audit-jobs", "id": DATASET,
            "licenses": [{"name": "CC0-1.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta))
    r = run([sys.executable, "-m", "kaggle", "datasets", "status", DATASET])
    if "not found" in (r.stdout + r.stderr).lower() or r.returncode != 0:
        r = run([sys.executable, "-m", "kaggle", "datasets", "create",
                 "-p", str(stage), "--dir-mode", "zip"])
    else:
        r = run([sys.executable, "-m", "kaggle", "datasets", "version",
                 "-p", str(stage), "-m", "refresh jobs", "--dir-mode", "zip"])
    print(r.stdout.strip() or r.stderr.strip())
    if r.returncode != 0:
        raise SystemExit(f"dataset push failed: {r.stderr.strip()}")


def wait_dataset_ready(timeout_s=1800, poll_s=30):
    """Block until the dataset version finishes processing.

    Kaggle accepts a kernel push whose dataset_sources are still being created
    and silently drops the attachment ('not valid dataset sources'), after
    which the kernel dies on a missing input file. Waiting here is what makes
    the attachment reliable.
    """
    import time as _t
    deadline = _t.time() + timeout_s
    while _t.time() < deadline:
        r = run([sys.executable, "-m", "kaggle", "datasets", "status", DATASET])
        s = (r.stdout + r.stderr).strip().lower()
        print(f"dataset status: {s[:80]}", flush=True)
        if "ready" in s:
            return True
        _t.sleep(poll_s)
    print("[warn] dataset not confirmed ready; pushing anyway", flush=True)
    return False


def push_kernel():
    r = run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(KERNEL_DIR),
             "--accelerator", "NvidiaTeslaT4"])
    print(r.stdout.strip() or r.stderr.strip())
    if r.returncode != 0:
        raise SystemExit(f"kernel push failed: {r.stderr.strip()}")


def status():
    r = run([sys.executable, "-m", "kaggle", "kernels", "status", KERNEL])
    out = (r.stdout + r.stderr).lower()
    for s in ("running", "queued", "complete", "error", "cancel"):
        if s in out:
            return s
    return "unknown"


def download():
    outdir = INJ
    r = run([sys.executable, "-m", "kaggle", "kernels", "output", KERNEL,
             "-p", str(outdir)])
    print(r.stdout.strip() or r.stderr.strip())
    return (outdir / "edits.jsonl").exists()


def wait(poll_s):
    while True:
        s = status()
        print(f"[{time.strftime('%H:%M')}] kernel {s}", flush=True)
        if s in ("complete", "error", "cancel", "unknown"):
            return s
        time.sleep(poll_s)


def main(max_rounds, poll_s):
    if not (INJ / "jobs.jsonl").exists():
        raise SystemExit("run inject.py --make-jobs first")
    push_dataset()
    wait_dataset_ready()
    for rnd in range(1, max_rounds + 1):
        print(f"=== round {rnd}/{max_rounds} ===", flush=True)
        push_kernel()
        # Settle before the first status read: Kaggle keeps reporting the
        # PREVIOUS version's terminal state for a while after a push, and a
        # stale 'complete' would end the round before the new run even starts.
        time.sleep(600)
        s = wait(poll_s)
        got = download()
        if s == "complete" and got:
            n = sum(1 for _ in open(INJ / "edits.jsonl"))
            print(f"DONE: {n} edits downloaded")
            return
        if not got:
            raise SystemExit(f"kernel ended '{s}' with no output; inspect logs: "
                             f"python3 -m kaggle kernels output {KERNEL}")
        print(f"kernel ended '{s}' with partial output; re-pushing to resume")
        # re-uploading partial edits as part of the dataset lets the kernel skip done jobs
        (INJ / "kaggle_dataset" / "edits.jsonl").write_bytes((INJ / "edits.jsonl").read_bytes())
        r = run([sys.executable, "-m", "kaggle", "datasets", "version",
                 "-p", str(INJ / "kaggle_dataset"), "-m", f"partial round {rnd}",
                 "--dir-mode", "zip"])
        print(r.stdout.strip() or r.stderr.strip())
        wait_dataset_ready()
    raise SystemExit("max rounds exhausted; partial edits are in data/inject/edits.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--poll-seconds", type=int, default=300)
    a = ap.parse_args()
    main(a.max_rounds, a.poll_seconds)
