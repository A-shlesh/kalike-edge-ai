# Event-day checklist (Raspberry Pi 5)

Three parts: **before** (at home, laptop), **at the venue** (Pi 5, offline), **after** (laptop, online). Commands are exact; replace only `<ANGLE_BRACKETS>`. Never quote a laptop number as a Pi number.

---

## A. Before the event (laptop)

### A1. Copy the bundle to TWO USB sticks
Use sticks of 4 GB or more; the bundle is 2.1 GB, so FAT32 is fine. In **PowerShell**, with your sticks' drive letters:
```powershell
Copy-Item "\\wsl.localhost\Ubuntu\root\kalike\dist\kalike_bundle.tar.gz" <E>:\
```
```powershell
Copy-Item "\\wsl.localhost\Ubuntu\root\kalike\dist\kalike_bundle.tar.gz" <F>:\
```
Check that each copy is complete: the two hashes must be identical.
```powershell
Get-FileHash "\\wsl.localhost\Ubuntu\root\kalike\dist\kalike_bundle.tar.gz", <E>:\kalike_bundle.tar.gz, <F>:\kalike_bundle.tar.gz
```

### A2. Put the repo on GitHub (needs internet; do it before the event)
Create an empty repository called `kalike` on github.com (no README), then in **WSL**:
```bash
cd ~/kalike && git remote add origin https://github.com/<YOUR-GITHUB-USER>/kalike.git
```
```bash
git push -u origin main
```
The models, binaries and `dist/` are git-ignored, so only code, docs and results are uploaded.

### A3. Ask the organisers, or bring
- the Pi 5's official 27 W USB-C power supply (under-voltage causes throttling), a micro-HDMI cable, a keyboard and a mouse;
- whether you may plug in your own USB stick;
- which OS image the Pi runs. The bundle supports Bookworm and Trixie (64-bit).

### A4. Know your pitch
Read `docs/PITCH.md` aloud once with a timer. The `[PI5: …]` slots get filled at the venue (step B7).

---

## B. At the venue (Pi 5, Wi-Fi OFF after step B2)
On the laptop, a full lesson took 36–157 s. **The Pi 5 time is not known yet, so allow time.**

### B1. Copy and set up (RUN_ON_PI.md steps 1–3)
```bash
cp /media/$USER/*/kalike_bundle.tar.gz ~/ && cd ~ && tar -xzf kalike_bundle.tar.gz && cd kalike_bundle
```
```bash
sha256sum -c --quiet SHA256SUMS && echo "copy OK"
```
```bash
./setup_pi.sh
```

### B2. Network off, then preflight: everything ✓
```bash
sudo rfkill block wifi
```
```bash
./kalike.sh preflight
```
Fix every ✗ (each prints its fix). `Network` must say **OFFLINE**. Keep the `Smoke test` line: it is your first real Pi 5 number.

### B3. Pick the faster runner build (skip if short on time; the default is fine)
```bash
./kalike.sh bench --quick
```
```bash
./use_binary.sh pi5-clang-kleidioff && ./kalike.sh bench --quick
```
Compare `End-to-end s` in the two newest `results/results_*.md`. If the default (`pi5-clang-kleidion`) was faster, switch back:
```bash
./use_binary.sh pi5-clang-kleidion
```

### B4. The organisers' passage
Save it as plain text. Paste it into nano, then press Ctrl+O, Enter, Ctrl+X:
```bash
mkdir -p data/event && nano data/event/passage.txt
```
Decide its class (`<N>`, e.g. 6), then make the lesson. The JSON is saved for the write-up:
```bash
./kalike.sh run --passage data/event/passage.txt --grade <N> --json > results/event_lesson.json
```
Show the same passage on screen in the pretty format:
```bash
./kalike.sh run --passage data/event/passage.txt --grade <N>
```
Read it like a picky student: does the summary say anything the passage does not? Are the answers right?
```bash
python3 scripts/show_lessons.py results/event_lesson.json
```

### B5. Benchmark on the Pi, including their passage
```bash
./kalike.sh bench --quick --passages data/passages data/event/passage.txt --grade <N>
```

### B6. Live demo
Start it as you begin speaking (a lesson is longer than the 60-second demo slot):
```bash
./demo.sh data/event/passage.txt <N>
```
Or the rehearsed passage: `./demo.sh` (passage 04, Class 9). Run the full `./kalike.sh preflight` a few minutes before going on stage, so the model is warm in the disk cache.

### B7. Fill the pitch numbers from the Pi's own log
```bash
python3 scripts/pitch_numbers.py --passage passage
```
(`--passage 04` gives the numbers for the default demo passage.) Write the three values into the `[PI5: …]` slots of PITCH.md.

### B8. Save the results for the write-up
```bash
mkdir -p /media/$USER/<STICK>/pi_results && cp -r results/* /media/$USER/<STICK>/pi_results/ && sync
```

---

## C. After (laptop, online)

### C1. Merge the Pi results into the repo
Copy `pi_results/` from the stick into Windows, then in WSL (the path is an example: a stick at E: appears as `/mnt/e`):
```bash
cd ~/kalike && source .venv/bin/activate && python scripts/merge_pi_results.py /mnt/<e>/pi_results/runs.jsonl
```
It prints the new `results/results_<date-time>.md`, which has a **laptop** table and a **pi5** table.

### C2. Update the docs with Pi numbers (real output only)
1. **README → Results:** add the `Host: pi5` table from that file, with its date, and update the "laptop only" note.
2. **docs/IMPACT.md:** replace the worked example with the event passage, using `python scripts/show_lessons.py results/event_lesson.json`. Give its run id, host `pi5` and the date.
3. **docs/PITCH.md:** keep the filled Pi numbers.

### C3. Commit and push
```bash
git add -A && git commit -m "Event day: Raspberry Pi 5 results" && git push
```
Final checklist on GitHub:
- README results table with **pi5** and the date
- docs/IMPACT.md with the event example
- results/runs.jsonl and results/results_*.md
- scripts/ (export, build, bundle, setup, preflight, demo)
- the "how to reproduce" commands in README.md

---

## If something goes wrong at the venue
| Problem | Do this |
|---|---|
| A ✗ in preflight | Do what its `fix:` line says. Missing or corrupted model: copy the bundle again from the second stick. |
| `Illegal instruction` | That is not a Pi 5: the builds use Pi 5 instructions. |
| The default build crashes or gives garbage | `./use_binary.sh pi5-clang-kleidioff` |
| A lesson is too slow for your slot | Show the same passage instantly from the cache (every valid live lesson is saved): `./kalike.sh run --passage data/event/passage.txt --grade <N> --use-cache`. The screen says **CACHED** with the original run's id; say so out loud. Or: `python3 scripts/show_lessons.py results/event_lesson.json` |
| `Could not make a fully valid lesson` | Run the same command again (retries are random); or show the summary, which usually passes. |
| Throttling / temperature warning | Official power supply, a fan or heatsink, a few minutes to cool. |
