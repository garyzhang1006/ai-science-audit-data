#!/bin/bash
# Polls the ALREADY-RUNNING Kaggle kernel and downloads its output when it
# finishes. Deliberately never pushes: a push would cancel the in-flight run.
# Once edits.jsonl lands, oneshot.py skips the GPU stage and continues.
cd "$(dirname "$0")"
K=YOUR_KAGGLE_USERNAME/estimator-audit-inject
INJ=../data/inject
for i in $(seq 1 300); do
  S=$(python3 -m kaggle kernels status "$K" 2>&1 | tr 'A-Z' 'a-z')
  echo "[$(date +%H:%M)] $S" >> await_kernel.log
  case "$S" in
    *running*|*queued*) sleep 300; continue ;;
  esac
  echo "[$(date +%H:%M)] terminal; downloading output" >> await_kernel.log
  python3 -m kaggle kernels output "$K" -p "$INJ" >> await_kernel.log 2>&1
  if [ -f "$INJ/edits.jsonl" ]; then
    echo "[$(date +%H:%M)] edits.jsonl present: $(wc -l < "$INJ/edits.jsonl") lines" >> await_kernel.log
  else
    echo "[$(date +%H:%M)] NO edits.jsonl in output" >> await_kernel.log
  fi
  break
done
echo "AWAIT-EXIT" >> await_kernel.log
