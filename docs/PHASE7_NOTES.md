# Phase 7 notes: Raspberry Pi 5 build, preflight, USB bundle

Target: **Raspberry Pi 5 only** (decided 2026-11-12), 64-bit Raspberry Pi OS Bookworm or Trixie.
**Not yet run on a real Pi 5**: everything below was checked on the laptop and under arm64 emulation (QEMU via Docker).

## Runner builds (scripts/build_runner_pi.sh)
Follows the official ExecuTorch v1.6.0 Raspberry Pi flow (`examples/raspberry_pi/setup.sh`: `cmake --preset llm` with a cross toolchain file, then the llama runner, Pi 5 flags `-march=armv8.2-a+dotprod+fp16 -mtune=cortex-a76`). The difference is the toolchain: a Debian 12 bookworm container with Debian's aarch64 libraries, instead of Arm GNU 14.3, which the tutorial says needs GLIBC 2.38 (Bookworm has 2.36).

| Build | Compiler | KleidiAI | Max GLIBC | Max GLIBCXX | Emulated Debian 12 | Emulated Debian 13 |
|---|---|---|---|---|---|---|
| `pi5-clang-kleidion` (**default**) | clang 16 | on | 2.34 | 3.4.30 | "Paris" ✓ | "Paris" ✓ |
| `pi5-clang-kleidioff` (backup) | clang 16 | off | 2.34 | 3.4.30 | "Paris" ✓ | "Paris" ✓ |

Each build folder holds `llama_main`, `libllama_runner.so` and `libatomic.so.1`, all with RUNPATH=`$ORIGIN`, so no LD_LIBRARY_PATH is needed.

### Problems hit, in order
1. ExecuTorch must live in a folder named exactly `executorch`; it is mounted at `/w/executorch`.
2. The build needs torch's C++ headers. The laptop's torch package is mounted read-only (ExecuTorch's `Utils.cmake` says cross builds may use the host copy).
3. Bookworm's CMake 3.25 is too old (`$<BUILD_LOCAL_INTERFACE>` needs 3.26). The laptop's pip CMake 4.4.4 is mounted.
4. **GCC 12.2 crashes** (internal compiler error) on KleidiAI's `kai_lhs_quant_pack_qai8dxp_bf16_neon.c`. With KleidiAI off and Pi 5 flags, it then failed on `_Float16` in C++ (needs GCC 13), and without `+fp16` on always_inline target mismatches in torch headers. **The GCC route was dropped; clang 16 builds both variants.**
5. The first emulated run failed: `libatomic.so.1: cannot open shared object file` (clang links it; minimal images lack it). It is now copied into each build folder, and RUNPATH is set on every `.so` too (RUNPATH only applies to an object's own dependencies).
6. The tokenizer logs `Re2 failed to compile regex ... invalid perl operator` and falls back to another regex engine. It is harmless: the token count for a full quiz prompt is **674 on both the laptop and the Pi 5 build**.

## Offline fixes found in this phase
- **textstat called `nltk.download('cmudict')` at runtime**, a hidden network request; it had silently downloaded on the laptop. The CMU dictionary (BSD-style licence, notice kept) is now shipped in `vendor/nltk_data`, and Kalike checks for it before calling textstat. If it is missing, the reading level is "unavailable"; nothing is ever downloaded. Tests patch `nltk.download` to fail.
- **numpy 2.5 does not support Python 3.11** (Bookworm). `requirements.txt` uses a version marker (2.4.6 on 3.11), and the bundle has one wheelhouse per Python version (cp311, cp313).

## kalike preflight
One line per check: host; GLIBC needed vs present; `llama_main` starts (catches a missing `.so`); every model and tokenizer present with matching sha256 (skipped with `--fast`); Python packages; offline dictionary; free RAM; CPU temperature; throttling (`vcgencmd`); CPU governor; network (read-only route check); and a 1-prompt smoke test with the lead model, logged to runs.jsonl (skipped with `--fast`).

## USB bundle (scripts/bundle_usb.sh)
`dist/kalike_bundle/` **2.3 GB**, `dist/kalike_bundle.tar.gz` **2.1 GB**: models 2.2 GB (qwen3_17b and llama32_1b), wheelhouse 52 MB, runner builds 21 MB, dictionary 3.7 MB, code, passages, `setup_pi.sh`, `use_binary.sh`, `kalike.sh`, `RUN_ON_PI.md` and `SHA256SUMS`.

## Rehearsal of RUN_ON_PI.md (emulated arm64 Debian 12, Python 3.11, no python3-venv)
Log: `results/bundle_rehearsal_arm64_emulated.log`.
- Extract, `sha256sum -c` and `./setup_pi.sh` all work, including the pip-from-wheel fallback when python3-venv is missing.
- `./kalike.sh preflight`: **READY, 0 problems**. All checksums match, and the smoke test with Qwen3-1.7B answered "Paris.". The 4 warnings are expected because this is not a Pi and has a network.
- `./kalike.sh run`: every `llama_main` call hit the then-120 s timeout, because emulation generated **1.0 tok/s**. Kalike stopped each call, tried the fallback model, and printed a clear message with a fix: no crash and no traceback.

Fixes made after the rehearsal:
- The timeout is now 300 s (still a hang guard).
- Impossible timings are dropped instead of shown (emulation reported a 20191.9 s TTFT in a 68 s run).
- `setup_pi.sh` no longer prints the scary ensurepip message.

**Emulated speed says nothing about the Pi 5.** The first real Pi 5 run (`./kalike.sh preflight`, then `./kalike.sh bench --quick` with each build) gives the real numbers.
