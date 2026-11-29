#!/usr/bin/env bash
# Same as `kalike preflight` (pass --fast to skip hashing and the smoke test).
# Works in the repo (uses .venv) and in the USB bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f ./kalike.sh ]]; then exec ./kalike.sh preflight "$@"; fi
exec .venv/bin/python -m kalike preflight "$@"
