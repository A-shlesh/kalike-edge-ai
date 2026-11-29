#!/usr/bin/env bash
# One command for the live demo: clear the screen, quick preflight, then one lesson.
#   ./demo.sh                                   passage 04 (The cell), Class 9
#   ./demo.sh data/passages/01.txt 6            any passage and class
# Works in the USB bundle (next to kalike.sh) and in the repo (scripts/demo.sh, uses .venv).
# Uses `preflight --fast`: no sha256 hashing and no smoke-test prompt, so it takes seconds.
# Run the full `preflight` before going on stage.
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$DIR/kalike.sh" ]]; then ROOT="$DIR"; KALIKE=("$ROOT/kalike.sh")
else ROOT="$(cd "$DIR/.." && pwd)"; KALIKE=("$ROOT/.venv/bin/python" -m kalike); fi
cd "$ROOT"

PASSAGE="${1:-data/passages/04.txt}"
GRADE="${2:-9}"

clear
echo "Kalike: offline summary + quiz   ($(date '+%H:%M'), $PASSAGE, Class $GRADE)"
echo
"${KALIKE[@]}" preflight --fast || echo "(preflight reported a problem: see the lines above)"
echo
"${KALIKE[@]}" run --passage "$PASSAGE" --grade "$GRADE"
