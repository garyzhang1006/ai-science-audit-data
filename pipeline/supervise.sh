#!/bin/bash
# Reruns the identical `python3 oneshot.py` command after any death.
# No run-size overrides; every stage resumes from what already exists on disk.
cd "$(dirname "$0")"
for i in $(seq 1 400); do
  echo "===== supervisor attempt $i at $(date) =====" >> oneshot.log
  python3 -u oneshot.py >> oneshot.log 2>&1
  rc=$?
  echo "===== attempt $i exited rc=$rc at $(date) =====" >> oneshot.log
  if [ $rc -eq 0 ]; then
    echo "SUPERVISOR: oneshot completed cleanly" >> oneshot.log
    break
  fi
  sleep 20
done
echo "SUPERVISOR-EXIT" >> oneshot.log
