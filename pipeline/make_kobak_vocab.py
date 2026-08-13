#!/usr/bin/env python3
"""Derive the Kobak excess-word list from a clone of berenslab/llm-excess-vocab.

Clones the repo (if absent) into data/kobak-repo, then searches it for the
released word list without assuming a file name: any csv/txt/tsv whose content
contains a known excess word ("delve") and parses as a word-per-row or
word-column table is a candidate; the largest candidate wins. Output:
data/kobak/excess_words.txt. Falls back cleanly (exit 0 with a warning) so the
oneshot driver continues on the builtin vocabulary if anything here fails.
"""
import csv, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "data" / "kobak-repo"
OUT = ROOT / "data" / "kobak" / "excess_words.txt"
URL = "https://github.com/berenslab/llm-excess-vocab"
WORD = re.compile(r"^[a-zA-Z][a-zA-Z-]{2,}$")


def clone():
    if REPO.exists():
        return True
    try:
        subprocess.run(["git", "clone", "--depth", "1", URL, str(REPO)],
                       check=True, timeout=300, capture_output=True)
        return True
    except Exception as e:
        print(f"[warn] clone failed ({e}); builtin vocabulary will be used")
        return False


def extract_words(path):
    words = set()
    try:
        text = path.read_text(errors="ignore")
    except Exception:
        return words
    if "delve" not in text.lower() and "delves" not in text.lower():
        return set()
    try:
        rows = list(csv.reader(text.splitlines()[:50000]))
    except Exception:
        return set()
    if not rows:
        return set()
    # pick the column with the highest share of word-like entries
    ncol = max(len(r) for r in rows)
    best_col, best_score = 0, -1.0
    for c in range(ncol):
        vals = [r[c].strip().strip('"') for r in rows[1:] if len(r) > c]
        if not vals:
            continue
        score = sum(bool(WORD.match(v)) for v in vals) / len(vals)
        if score > best_score:
            best_col, best_score = c, score
    if best_score < 0.8:
        return set()
    for r in rows[1:]:
        if len(r) > best_col:
            v = r[best_col].strip().strip('"').lower()
            if WORD.match(v):
                words.add(v)
    return words


def main():
    if not clone():
        return
    best, best_file = set(), None
    for p in REPO.rglob("*"):
        if p.suffix.lower() in (".csv", ".txt", ".tsv") and p.stat().st_size < 5_000_000:
            w = extract_words(p)
            if len(w) > len(best):
                best, best_file = w, p
    if len(best) < 50:
        print(f"[warn] no plausible word list found in {REPO}; builtin vocabulary will be used")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(sorted(best)) + "\n")
    print(f"[ok] {len(best)} words from {best_file} -> {OUT}")


if __name__ == "__main__":
    main()
    sys.exit(0)
