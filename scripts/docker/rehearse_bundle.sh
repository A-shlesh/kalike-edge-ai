#!/usr/bin/env bash
# Rehearse RUN_ON_PI.md inside an arm64 Debian container (emulated on the laptop).
# Mounted: /usb/kalike_bundle.tar.gz (read-only). Network is used ONLY to apt-install python3 into the
# blank container (Raspberry Pi OS already has it); Kalike's own steps then run with the network cut.
set -euo pipefail
apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 >/dev/null
echo "== container: $(uname -m), $(ldd --version | head -1), $(python3 --version)"
python3 -m venv --help >/dev/null 2>&1 && echo "venv module present" || echo "no python3-venv (tests setup_pi.sh fallback)"

echo "== step 1: copy + extract"
cp /usb/kalike_bundle.tar.gz ~/ && cd ~ && tar -xzf kalike_bundle.tar.gz && cd kalike_bundle
echo "== step 2: verify"
sha256sum -c --quiet SHA256SUMS && echo "copy OK"
echo "== step 3: setup (network is still on in this container; setup uses --no-index so it never downloads)"
./setup_pi.sh
echo "== step 6: one lesson"
./kalike.sh run --passage data/passages/03.txt --grade 8
