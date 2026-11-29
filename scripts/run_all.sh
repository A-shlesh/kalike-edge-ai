#!/usr/bin/env bash
# Make a lesson for every test passage; skip ones already saved.
cd ~/kalike && source .venv/bin/activate && mkdir -p results/pi_lessons
for f in data/passages/*.txt; do
  id=$(basename "$f" .txt)
  out="results/pi_lessons/$id.json"
  [ -s "$out" ] && { echo "== $id already done, skipping"; continue; }
  g=$(grep "^$id.txt:" data/passages/grades.yaml | awk '{print $2}')
  echo "== $id (Class $g) started $(date +%T)"
  if kalike run --passage "$f" --grade "$g" --json > "$out"; then r="VALID"; else r="NOT VALID"; fi
  echo "   $id: $r at $(date +%T)"
done
echo "ALL DONE $(date +%T)"
