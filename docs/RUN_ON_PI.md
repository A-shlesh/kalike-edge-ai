# Run Kalike on the Raspberry Pi (offline)

For a **Raspberry Pi 5** with **64-bit Raspberry Pi OS** (Bookworm or Trixie). No internet is needed at any step. The runner builds use Pi 5 CPU instructions, so they will not run on a Pi 4.

## 1. Copy the bundle off the USB stick
Plug in the USB stick. Raspberry Pi OS mounts it under `/media/$USER/<stick name>`.
```bash
ls /media/$USER/
```
```bash
cp /media/$USER/*/kalike_bundle.tar.gz ~/
```
```bash
cd ~ && tar -xzf kalike_bundle.tar.gz && cd kalike_bundle
```

## 2. Check the copy is complete (optional, about 1 minute)
```bash
sha256sum -c --quiet SHA256SUMS && echo "copy OK"
```

## 3. Set up (offline, about 1 minute)
```bash
./setup_pi.sh
```
It installs the Python packages from `wheelhouse/` (no internet), sets the CPU governor to `performance` if it can, and ends by running the preflight check.

## 4. Turn the network off
Turn Wi-Fi off (menu bar → Wi-Fi icon → Turn Off Wireless LAN) and unplug any Ethernet cable. Or, from a terminal:
```bash
sudo rfkill block wifi
```

## 5. Preflight: everything should be ✓
```bash
./kalike.sh preflight
```
Fix every red ✗ line; each one prints its fix. A yellow `!` is a warning only. For the demo, `Network` must show **OFFLINE**.

## 6. Make a lesson
```bash
./kalike.sh run --passage data/passages/01.txt --grade 6
```
For your own passage: save it as a plain text file, then use it with the right class:
```bash
./kalike.sh run --passage data/event/passage.txt --grade 6
```
Add `--json` to get the full result as JSON. Every run is logged to `results/runs.jsonl`.

Every **valid** lesson is also saved in `results/cache/`. To show it again instantly (for example in a short demo slot), add `--use-cache`. The screen then says **CACHED** with the original run's id and time; no new inference happens. The cache is ignored automatically if the passage, class, models, settings or code change.

## 7. Benchmark (optional)
```bash
./kalike.sh bench --quick
```
It writes a new `results/results_<date-time>.md`.

## 8. Pick the faster runner build (once, on a new Pi)
The bundle holds two `llama_main` builds:
- `pi5-clang-kleidion` (the default): clang 16, Pi 5 flags, Arm's KleidiAI kernels on;
- `pi5-clang-kleidioff` (the backup): clang 16, Pi 5 flags, KleidiAI off.

Both passed the same test under arm64 emulation; only a real Pi 5 can say which is faster. List them:
```bash
./use_binary.sh
```
Benchmark the default, switch, and benchmark again:
```bash
./kalike.sh bench --quick
```
```bash
./use_binary.sh pi5-clang-kleidioff && ./kalike.sh preflight
```
```bash
./kalike.sh bench --quick
```
Compare `tok/s` and `End-to-end s` in the two newest `results/results_*.md` files, and keep the faster build with `./use_binary.sh <name>`.

## If something goes wrong
| Problem | Fix |
|---|---|
| `GLIBC_2.xx not found` | Use this bundle's `bin/pi5-*` builds: they need GLIBC 2.36 at most (Bookworm) and also run on Trixie. |
| `Illegal instruction` | This is not a Pi 5: the builds use Pi 5 (Cortex-A76) instructions. |
| A crash or wrong output with the default build | Switch to the backup: `./use_binary.sh pi5-clang-kleidioff` |
| `Re2 failed to compile regex ... invalid perl operator` in the output | Harmless: the tokenizer falls back to another regex engine (same token counts as the laptop build). |
| `No wheels for Python 3.x` | The bundle has wheels for Python 3.11 (Bookworm) and 3.13 (Trixie) only. Check `python3 --version`. |
| `sha256 does NOT match` | Copy the bundle from the USB stick again. |
| Very slow, or `Throttling` warning | Use the official power supply and a fan or heatsink; check the CPU governor line in preflight. |
| `Free RAM` warning | Close the web browser and other programs. |
