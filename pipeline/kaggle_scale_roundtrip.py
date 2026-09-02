#!/usr/bin/env python3
"""Kaggle round-trip for the editor-scale arm (Qwen2.5-14B, light jobs).

Differs from kaggle_roundtrip.py in three ways that matter:

  * It does not create or version the jobs dataset. The scale arm reuses the
    jobs.jsonl already published in estimator-audit-jobs, so there is no
    dataset-processing wait and no risk of Kaggle dropping the attachment.
  * It downloads edits_scale.jsonl, keyed to model "qwen14b", which keeps the
    scale arm separable from the four thousand five hundred 7B edits instead of
    silently merging into them.
  * On a partial run it versions the partial output back into the dataset so a
    re-push resumes rather than restarting.

Usage:  python3 pipeline/kaggle_scale_roundtrip.py [--max-rounds 3]
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INJ = ROOT / "data" / "inject"
KERNEL_DIR = ROOT / "kaggle_kernel_scale"
DATASET = "YOUR_KAGGLE_USERNAME/estimator-audit-jobs"
KERNEL = "YOUR_KAGGLE_USERNAME/estimator-audit-scale"
OUTNAME = "edits_scale.jsonl"


def run(args, **kw):
    print("+", " ".join(args), flush=True)
    return subprocess.run(args, capture_output=True, text=True, timeout=1800, **kw)


# The Kaggle CLI reports a refused push on STDOUT and still exits 0, so
# returncode alone reads a rejection as success and the driver then polls a
# kernel that never started. Match the message text instead.
PUSH_ERRORS = ("kernel push error", "maximum batch gpu session count",
               "too many requests", "not valid dataset sources")


def push_kernel():
    """Return True on a real push, False when Kaggle refused it."""
    r = run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(KERNEL_DIR),
             "--accelerator", "NvidiaTeslaT4"])
    out = (r.stdout + r.stderr).strip()
    print(out)
    if r.returncode != 0 or any(e in out.lower() for e in PUSH_ERRORS):
        return False
    return True


def push_when_slot_free(retry_s, deadline_s):
    """Queue behind the account's other GPU sessions rather than cancelling them.

    Kaggle allows two concurrent batch GPU sessions per account. When both are
    busy the push is refused outright, so the only correct move is to wait: the
    user's other runs are theirs, and killing one to make room is never this
    driver's call.
    """
    t0 = time.time()
    attempt = 0
    while time.time() - t0 < deadline_s:
        attempt += 1
        if push_kernel():
            print(f"push accepted on attempt {attempt}", flush=True)
            return True
        waited = (time.time() - t0) / 60
        print(f"[{time.strftime('%H:%M')}] GPU slots busy, waited {waited:.0f}min; "
              f"retrying in {retry_s // 60}min", flush=True)
        time.sleep(retry_s)
    return False


def status():
    r = run([sys.executable, "-m", "kaggle", "kernels", "status", KERNEL])
    out = (r.stdout + r.stderr).lower()
    for s in ("running", "queued", "complete", "error", "cancel"):
        if s in out:
            return s
    return "unknown"


def download():
    r = run([sys.executable, "-m", "kaggle", "kernels", "output", KERNEL, "-p", str(INJ)])
    print(r.stdout.strip() or r.stderr.strip())
    return (INJ / OUTNAME).exists()


def wait(poll_s):
    while True:
        s = status()
        n = 0
        if (INJ / OUTNAME).exists():
            n = sum(1 for _ in open(INJ / OUTNAME))
        print(f"[{time.strftime('%H:%M')}] kernel {s}  (local {n} edits)", flush=True)
        if s in ("complete", "error", "cancel", "unknown"):
            return s
        time.sleep(poll_s)


def version_partial(msg):
    stage = INJ / "kaggle_dataset"
    (stage / OUTNAME).write_bytes((INJ / OUTNAME).read_bytes())
    r = run([sys.executable, "-m", "kaggle", "datasets", "version",
             "-p", str(stage), "-m", msg, "--dir-mode", "zip"])
    print(r.stdout.strip() or r.stderr.strip())
    for _ in range(60):
        s = run([sys.executable, "-m", "kaggle", "datasets", "status", DATASET])
        if "ready" in (s.stdout + s.stderr).lower():
            return
        time.sleep(30)
    print("[warn] dataset not confirmed ready; pushing anyway", flush=True)


def main(max_rounds, poll_s):
    for rnd in range(1, max_rounds + 1):
        print(f"=== round {rnd}/{max_rounds} ===", flush=True)
        # A refused push costs one API call and creates no kernel version, so the
        # retry interval is set by how fast we want to claim a slot the moment it
        # opens, not by politeness. Two minutes keeps us under 30 calls an hour,
        # which stayed clear of the 429 the status endpoint returned earlier,
        # while never leaving a freed slot sitting idle for long enough that
        # another queued job takes it first.
        if not push_when_slot_free(retry_s=120, deadline_s=24 * 3600):
            raise SystemExit("no free Kaggle GPU slot within 24 h")
        # Kaggle reports the PREVIOUS version's terminal state for a while
        # after a push; a stale 'complete' would end the round immediately.
        time.sleep(600)
        s = wait(poll_s)
        got = download()
        if s == "complete" and got:
            n = sum(1 for _ in open(INJ / OUTNAME))
            print(f"DONE: {n} scale edits downloaded")
            return
        if not got:
            raise SystemExit(f"kernel ended '{s}' with no output; inspect logs: "
                             f"python3 -m kaggle kernels output {KERNEL}")
        print(f"kernel ended '{s}' with partial output; re-pushing to resume")
        version_partial(f"scale partial round {rnd}")
    raise SystemExit(f"max rounds exhausted; partial edits in {INJ/OUTNAME}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--poll-seconds", type=int, default=300)
    a = ap.parse_args()
    main(a.max_rounds, a.poll_seconds)
