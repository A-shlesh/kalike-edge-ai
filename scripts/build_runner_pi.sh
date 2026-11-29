#!/usr/bin/env bash
# Build llama_main for Raspberry Pi OS 64-bit (aarch64), GLIBC-safe.
#
# Follows the official ExecuTorch v1.6.0 Raspberry Pi flow (examples/raspberry_pi/setup.sh and
# docs/source/raspberry_pi_llama_tutorial.md): `cmake --preset llm` with a cross toolchain file, then
# the llama runner, with the same per-model CPU flags. One change: instead of the Arm GNU toolchain
# 14.3 (which the tutorial says produces binaries needing GLIBC 2.38, while Raspberry Pi OS Bookworm
# has 2.36), we build in a Debian 12 bookworm container against Debian's aarch64 libraries, so the
# binary needs GLIBC 2.36 / GCC 12 libstdc++ at most and runs on Raspberry Pi OS Bookworm and Trixie.
#
# Usage: scripts/build_runner_pi.sh [pi4|pi5]
#   pi4 = -march=armv8-a -mtune=cortex-a72                   (runs on Pi 4 and Pi 5)
#   pi5 = -march=armv8.2-a+dotprod+fp16 -mtune=cortex-a76    (Pi 5 only)
# Environment:
#   COMPILER=gcc|clang  (default gcc). Debian 12's GCC 12.2 crashes (internal compiler error) on KleidiAI's
#                       kai_lhs_quant_pack_qai8dxp_bf16_neon.c, so a KleidiAI build needs clang.
#   KLEIDI=ON|OFF       (default: OFF with gcc, ON with clang). Arm KleidiAI micro-kernels in XNNPACK.
# Output: bin/<target>-<compiler>-kleidi<on|off>/llama_main + libllama_runner.so, RPATH=$ORIGIN.
set -euo pipefail

TARGET="${1:-pi5}"
case "$TARGET" in
  pi4) ARCH_FLAGS="-march=armv8-a -mtune=cortex-a72" ;;
  pi5) ARCH_FLAGS="-march=armv8.2-a+dotprod+fp16 -mtune=cortex-a76" ;;
  *) echo "Usage: $0 [pi4|pi5]" >&2; exit 1 ;;
esac
COMPILER="${COMPILER:-gcc}"
case "$COMPILER" in
  gcc) KLEIDI="${KLEIDI:-OFF}"; IMAGE="kalike-pi-cross:bookworm"; DOCKERFILE="Dockerfile.pi-cross"
       CC_LINES="set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)" ;;
  clang) KLEIDI="${KLEIDI:-ON}"; IMAGE="kalike-pi-cross-clang:bookworm"; DOCKERFILE="Dockerfile.pi-cross-clang"
       CC_LINES="set(CMAKE_C_COMPILER clang-16)
set(CMAKE_CXX_COMPILER clang++-16)
set(CMAKE_C_COMPILER_TARGET aarch64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET aarch64-linux-gnu)
set(CMAKE_ASM_COMPILER_TARGET aarch64-linux-gnu)" ;;
  *) echo "COMPILER must be gcc or clang" >&2; exit 1 ;;
esac
if [[ "$COMPILER" == gcc && "$TARGET" == pi5 ]]; then
  # GCC 12 has no C++ _Float16, which XNNPACK's headers use when +fp16 is on ("'_Float16' does not name
  # a type"). Keep dotprod (the 8-bit dot-product instructions our quantised models use); drop +fp16.
  ARCH_FLAGS="-march=armv8.2-a+dotprod -mtune=cortex-a76"
fi
VARIANT="$TARGET-$COMPILER-kleidi$(echo "$KLEIDI" | tr 'A-Z' 'a-z')"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ET_SRC="${ET_SRC:-$HOME/src/executorch}"   # executorch checkout at tag v1.6.0
OUT="cmake-out-$VARIANT"                    # separate from the host build in cmake-out/
TORCHGEN="$(ls -d "$ROOT"/.venv/lib/python3*/site-packages/torchgen | head -1)"  # pure Python, needed by codegen
# torch's C++ headers: ExecuTorch locates the torch package with importlib find_spec (no import) and uses
# its include/ folder; tools/cmake/Utils.cmake says cross builds can use the host's copy.
TORCH_PKG="$(ls -d "$ROOT"/.venv/lib/python3*/site-packages/torch | head -1)"
# CMake >= 3.26 is needed; Bookworm has 3.25. Use the laptop venv's pip CMake (self-contained binary).
CMAKE_DATA="$(ls -d "$ROOT"/.venv/lib/python3*/site-packages/cmake/data | head -1)"

docker info >/dev/null 2>&1 || { echo "Docker is not reachable from WSL. Enable WSL integration in Docker Desktop." >&2; exit 1; }
docker build -q -t kalike-pi-cross:bookworm -f "$ROOT/scripts/docker/Dockerfile.pi-cross" "$ROOT/scripts/docker" >/dev/null
[[ "$COMPILER" == gcc ]] || docker build -q -t "$IMAGE" -f "$ROOT/scripts/docker/$DOCKERFILE" "$ROOT/scripts/docker" >/dev/null

TOOLCHAIN="kalike-toolchain-$VARIANT.cmake"
cat > "$ET_SRC/$TOOLCHAIN" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_CROSSCOMPILING TRUE)
$CC_LINES
set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
set(CMAKE_C_FLAGS "\${CMAKE_C_FLAGS} $ARCH_FLAGS" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS "\${CMAKE_CXX_FLAGS} $ARCH_FLAGS" CACHE STRING "" FORCE)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
EOF

echo "== building $VARIANT ($ARCH_FLAGS, KleidiAI $KLEIDI)"
docker run --rm \
  -v "$ET_SRC":/w/executorch -v "$TORCHGEN":/pydeps/torchgen:ro -v "$TORCH_PKG":/pydeps/torch:ro \
  -v "$CMAKE_DATA":/opt/cmake:ro -e PATH=/opt/cmake/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -v "$ROOT/scripts/docker":/kalike-scripts:ro \
  -e PYTHONPATH=/pydeps \
  -w /w/executorch "$IMAGE" bash -euo pipefail -c "
    git config --global --add safe.directory '*'
    cmake --preset llm \
      -DCMAKE_TOOLCHAIN_FILE=/w/executorch/$TOOLCHAIN \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/w/executorch/$OUT \
      -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
      -DEXECUTORCH_XNNPACK_ENABLE_KLEIDI=$KLEIDI \
      -DPYTHON_EXECUTABLE=python3 \
      -B /w/executorch/$OUT
    cmake --build /w/executorch/$OUT -j\$(nproc) --target install --config Release
    cmake -DCMAKE_TOOLCHAIN_FILE=/w/executorch/$TOOLCHAIN \
      -DCMAKE_INSTALL_PREFIX=/w/executorch/$OUT \
      -DCMAKE_FIND_ROOT_PATH='/usr/aarch64-linux-gnu;/w/executorch/$OUT' \
      -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=python3 \
      -B /w/executorch/$OUT/examples/models/llama examples/models/llama
    cmake --build /w/executorch/$OUT/examples/models/llama -j\$(nproc) --config Release
    rm -rf /w/executorch/$OUT/dist && mkdir -p /w/executorch/$OUT/dist
    cp /w/executorch/$OUT/examples/models/llama/llama_main /w/executorch/$OUT/examples/models/llama/runner/libllama_runner.so /w/executorch/$OUT/dist/
    /kalike-scripts/finish_runner_dir.sh /w/executorch/$OUT/dist   # libatomic if needed, RUNPATH=\$ORIGIN, strip
  "

rm -rf "$ROOT/bin/$VARIANT" && mkdir -p "$ROOT/bin/$VARIANT"
cp "$ET_SRC/$OUT/dist/"* "$ROOT/bin/$VARIANT/"
echo "$ARCH_FLAGS | KleidiAI $KLEIDI | $COMPILER | ExecuTorch v1.6.0 | built $(date -u +%F)" > "$ROOT/bin/$VARIANT/BUILD_INFO.txt"
echo "== built bin/$VARIANT:"
ls -lh "$ROOT/bin/$VARIANT"
file "$ROOT/bin/$VARIANT/llama_main"
for f in $(cd "$ROOT/bin/$VARIANT" && ls llama_main *.so*); do
  echo "$f max GLIBC: $(strings "$ROOT/bin/$VARIANT/$f" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)," \
       "max GLIBCXX: $(strings "$ROOT/bin/$VARIANT/$f" | grep -o 'GLIBCXX_[0-9.]*' | sort -uV | tail -1)"
done
