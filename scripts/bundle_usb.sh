#!/usr/bin/env bash
# Build the offline USB bundle: dist/kalike_bundle/ and dist/kalike_bundle.tar.gz
#
# Contents: Kalike code, config, every Pi 5 runner build found in bin/pi5-* (llama_main +
# libllama_runner.so each), the models in the fallback chain (+ CHECKSUMS.txt), wheelhouses for
# Python 3.11 (Bookworm) and 3.13 (Trixie), the CMU dictionary, test passages, setup_pi.sh,
# use_binary.sh, a `kalike` launcher and RUN_ON_PI.md.
# DEFAULT_BINARY picks the build config.yaml points at (default: clang + KleidiAI; the clang build without
# KleidiAI is the backup).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
B=dist/kalike_bundle
PYVERS="311 313"
DEFAULT_BINARY="${DEFAULT_BINARY:-pi5-clang-kleidion}"

[[ -f "bin/$DEFAULT_BINARY/llama_main" && -f "bin/$DEFAULT_BINARY/libllama_runner.so" ]] || {
  echo "bin/$DEFAULT_BINARY is missing. Build it: COMPILER=clang scripts/build_runner_pi.sh pi5" >&2; exit 1; }
source .venv/bin/activate

# Wheels, one set per Pi Python version. pip evaluates markers against THIS python, so write a
# per-version requirements file with the markers already applied.
for py in $PYVERS; do
  v="${py:0:1}.${py:1}"
  python - "$v" > "dist/requirements-cp$py.txt" <<'EOF'
import sys
from packaging.requirements import Requirement
env = {"python_version": sys.argv[1], "python_full_version": sys.argv[1] + ".0",
       "platform_machine": "aarch64", "sys_platform": "linux"}
for line in open("requirements.txt"):
    line = line.split("#")[0].strip()
    if line:
        r = Requirement(line)
        if r.marker is None or r.marker.evaluate(env):
            print(f"{r.name}{r.specifier}")
EOF
  if [[ ! -d "dist/wheelhouse/cp$py" ]] || [[ -z "$(ls -A "dist/wheelhouse/cp$py")" ]]; then
    mkdir -p "dist/wheelhouse/cp$py"
    pip download -q -r "dist/requirements-cp$py.txt" --dest "dist/wheelhouse/cp$py" --only-binary=:all: \
      --platform manylinux2014_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux_2_28_aarch64 \
      --platform linux_aarch64 --python-version "$py" --implementation cp
  fi
done
[[ -n "$(ls dist/wheelhouse/pip-*.whl 2>/dev/null)" ]] || pip download -q pip --no-deps --dest dist/wheelhouse

rm -rf "$B" dist/kalike_bundle.tar.gz
mkdir -p "$B/bin" "$B/models" "$B/data" "$B/results" "$B/wheelhouse" "$B/scripts" "$B/vendor"
cp -r kalike "$B/" && rm -rf "$B/kalike/__pycache__"
cp NOTICE.md requirements.txt pyproject.toml "$B/"
mkdir -p "$B/licenses" && cp models/llama32_1b_spinquant_community/README.md "$B/licenses/LLAMA_3.2_COMMUNITY_LICENSE.md"  # Llama 3.2 licence text (model card front matter), required when redistributing
cp dist/requirements-cp*.txt "$B/"
for d in bin/pi5-*; do
  [[ -f "$d/llama_main" && -f "$d/libllama_runner.so" ]] && cp -r "$d" "$B/bin/"
done
echo "runner builds: $(ls "$B/bin" | tr '\n' ' ')(default $DEFAULT_BINARY)"
cp -r vendor/nltk_data "$B/vendor/"
cp -r data/passages "$B/data/"
cp -r dist/wheelhouse/* "$B/wheelhouse/"
cp scripts/setup_pi.sh scripts/use_binary.sh scripts/demo.sh "$B/" && cp scripts/preflight.sh scripts/check_screen_vs_log.py scripts/pitch_numbers.py scripts/show_lessons.py "$B/scripts/"
sed "s#^  binary: .*#  binary: bin/$DEFAULT_BINARY/llama_main#" config.yaml > "$B/config.yaml"

# Models: only those in the fallback chain, with their CHECKSUMS.txt lines.
python - "$B" <<'EOF'
import shutil, sys
from pathlib import Path
from kalike.config import load_config
b = Path(sys.argv[1]); root = Path("models").resolve()
sums = {l.split()[1]: l for l in Path("models/CHECKSUMS.txt").read_text().splitlines() if l.strip()}
keep = []
for spec in load_config().models:
    for p in (spec.pte, spec.tokenizer):
        rel = p.relative_to(root)
        (b / "models" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, b / "models" / rel)
        keep.append(sums[str(rel)])
    cfg_json = spec.tokenizer.parent / "tokenizer_config.json"
    if cfg_json.is_file():
        shutil.copy2(cfg_json, b / "models" / cfg_json.relative_to(root))
(b / "models" / "CHECKSUMS.txt").write_text("\n".join(keep) + "\n")
print("models:", ", ".join(s.name for s in load_config().models))
EOF

cat > "$B/kalike.sh" <<'EOF'
#!/usr/bin/env bash
# Kalike launcher for the bundle: ./kalike.sh run --passage data/passages/01.txt --grade 6
DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$DIR/.venv/bin/python" -m kalike "$@"
EOF
chmod +x "$B/kalike.sh" "$B/setup_pi.sh" "$B/use_binary.sh" "$B/demo.sh" "$B"/bin/*/llama_main "$B/scripts/preflight.sh"
cp docs/RUN_ON_PI.md docs/EVENT_DAY.md "$B/" && mkdir -p "$B/docs" && cp docs/PITCH.md docs/IMPACT.md docs/STUDY_GUIDE.md README.md "$B/docs/"
(cd "$B" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

tar -C dist -czf dist/kalike_bundle.tar.gz kalike_bundle
echo "== bundle:"
du -sh "$B" dist/kalike_bundle.tar.gz
du -sh "$B"/* | sort -h
