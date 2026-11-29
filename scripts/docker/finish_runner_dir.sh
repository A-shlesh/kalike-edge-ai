#!/usr/bin/env bash
# Run INSIDE the cross-compile container on a folder holding llama_main + libllama_runner.so.
# Makes the folder self-contained for Raspberry Pi OS:
#  - copies libatomic.so.1 from Debian 12's aarch64 libraries (clang builds link it; a minimal OS may lack it;
#    GCC runtime library, redistributable under the GCC Runtime Library Exception),
#  - sets RUNPATH=$ORIGIN on llama_main AND every .so (RUNPATH only applies to an object's own deps),
#  - strips debug symbols.
set -euo pipefail
dir="$1"
if aarch64-linux-gnu-readelf -d "$dir/llama_main" "$dir/libllama_runner.so" | grep -q 'libatomic.so.1'; then
  cp -L /usr/aarch64-linux-gnu/lib/libatomic.so.1 "$dir/"
fi
for f in "$dir"/llama_main "$dir"/*.so*; do
  patchelf --set-rpath '$ORIGIN' "$f"
  aarch64-linux-gnu-strip "$f"
done
for f in "$dir"/llama_main "$dir"/*.so*; do
  echo "$(basename "$f"): RUNPATH=$(patchelf --print-rpath "$f"), needs: $(aarch64-linux-gnu-readelf -d "$f" | grep NEEDED | grep -o '\[.*\]' | tr -d '[]' | tr '\n' ' ')"
done
