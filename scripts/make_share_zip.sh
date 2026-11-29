#!/usr/bin/env bash
# Make a small zip of the project for friends to study: code, docs, tests, passages, scripts, results.
# Uses `git archive`, so it holds exactly the committed files: NO git history (which contains the
# committer's email), no .venv, no models or binaries (git-ignored, ~2.2 GB), no cache.
# The big runnable Pi bundle (models included) is separate: dist/kalike_bundle.tar.gz.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "$(git status --porcelain)" ]]; then
  echo "Uncommitted changes: commit first, so the zip matches the repo." >&2
  exit 1
fi
mkdir -p dist
OUT="dist/kalike_source_$(date +%Y%m%d).zip"
git archive --format=zip --prefix=kalike/ -o "$OUT" HEAD
echo "== $OUT ($(du -h "$OUT" | cut -f1), $(unzip -l "$OUT" | tail -1 | awk '{print $2}') files, commit $(git rev-parse --short HEAD))"
echo "Start with kalike/docs/STUDY_GUIDE.md"
