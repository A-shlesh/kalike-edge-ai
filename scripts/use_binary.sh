#!/usr/bin/env bash
# Switch which llama_main build Kalike uses (edits runner.binary in config.yaml).
#   ./use_binary.sh                      list the builds and show the current one
#   ./use_binary.sh pi5-clang-kleidion   use that build
set -euo pipefail
cd "$(dirname "$0")"
current="$(grep -E '^  binary:' config.yaml | awk '{print $2}')"
if [[ $# -eq 0 ]]; then
  echo "current: $current"
  echo "available:"; for d in bin/*/; do [[ -f "$d/llama_main" ]] && echo "  $(basename "$d")"; done
  exit 0
fi
[[ -f "bin/$1/llama_main" ]] || { echo "No build bin/$1. Run ./use_binary.sh to list them." >&2; exit 1; }
sed -i "s#^  binary: .*#  binary: bin/$1/llama_main#" config.yaml
echo "now using bin/$1/llama_main (was $current). Check it with: ./kalike.sh preflight"
