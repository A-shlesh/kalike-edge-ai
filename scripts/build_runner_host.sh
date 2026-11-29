#!/usr/bin/env bash
# Build the ExecuTorch LLM runner (llama_main) for this host (x86_64 Linux / WSL2), Release.
# Source: executorch v1.6.0 examples/models/llama/README.md "Step 3: Run on your computer to validate":
#   1) cmake --workflow llm-release        (root CMakePresets.json; preset file tools/cmake/preset/llm.cmake
#      turns on XNNPACK, optimized + quantized + LLM custom kernels, and the LLM runner extension)
#   2) cd examples/models/llama && cmake --workflow --preset llama-release
# Output: $ET_SRC/cmake-out/examples/models/llama/llama_main, copied to bin/host/llama_main.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ET_SRC="${ET_SRC:-$HOME/src/executorch}"   # executorch checkout at tag v1.6.0, submodules initialised

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"         # provides python and cmake>=3.29 (pip)
export CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-$(nproc)}"

cd "$ET_SRC"
git submodule update --init --recursive --depth 1
cmake --workflow llm-release

pushd examples/models/llama >/dev/null
cmake --workflow --preset llama-release
popd >/dev/null

mkdir -p "$ROOT/bin/host"
cp cmake-out/examples/models/llama/llama_main "$ROOT/bin/host/llama_main"
ls -lh "$ROOT/bin/host/llama_main"
file "$ROOT/bin/host/llama_main"
