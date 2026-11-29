#!/usr/bin/env bash
# Set up Kalike ON THE RASPBERRY PI, fully offline, from the USB bundle folder.
# Run from inside the copied bundle:   ./setup_pi.sh
#
# 1. Creates .venv with the Pi's own python3 and installs the wheels from wheelhouse/cpXY (no internet).
# 2. Makes the runner builds executable (each bin/<build>/llama_main finds libllama_runner.so next to it:
#    RPATH=$ORIGIN, so no LD_LIBRARY_PATH is needed) and shows which build config.yaml uses.
# 3. Sets the CPU governor to "performance" if sudo works without a password (else prints the command).
# 4. Runs `./kalike.sh preflight`.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -m)" == "aarch64" ]] || die "This is $(uname -m), not aarch64. Use 64-bit Raspberry Pi OS."
command -v python3 >/dev/null || die "python3 not found. Raspberry Pi OS includes it; check the OS image."
PYV="$(python3 -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
WH="wheelhouse/cp$PYV"
[[ -d "$WH" ]] || die "No wheels for Python ${PYV:0:1}.${PYV:1} (bundle has: $(ls wheelhouse | tr '\n' ' ')). \
Rebuild the bundle on the laptop with that version."

say "Python $(python3 --version | cut -d' ' -f2), wheels from $WH"
if [[ ! -x .venv/bin/python ]]; then
  if python3 -c "import ensurepip" 2>/dev/null; then
    python3 -m venv .venv
  else
    # No python3-venv package (no ensurepip): make the venv without pip, then run pip from its bundled wheel.
    echo "python3-venv is not installed: using the bundled pip instead (fine)."
    python3 -m venv --without-pip .venv
    PIPWHL="$(ls wheelhouse/pip-*.whl | head -1)"
    .venv/bin/python "$PIPWHL/pip" install --no-index "$PIPWHL" -q
  fi
fi
.venv/bin/python -m pip install --no-index --find-links "$WH" -r "requirements-cp$PYV.txt" -q
.venv/bin/python -c "import numpy, rapidfuzz, textstat, yaml, psutil, rich, nltk; print('packages OK')"

say "Runner"
chmod +x bin/*/llama_main kalike.sh use_binary.sh
./use_binary.sh

say "CPU governor"
GOV=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
if [[ -f "$GOV" ]]; then
  if [[ "$(cat "$GOV")" == "performance" ]]; then
    echo "already performance"
  elif sudo -n true 2>/dev/null; then
    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null && echo "set to performance"
  else
    echo "Could not set it (sudo needs a password). Optional, for speed:"
    echo "  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
  fi
fi

say "Preflight"
./kalike.sh preflight || true
