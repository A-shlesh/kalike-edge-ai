# Kalike

**An offline study companion that turns one textbook passage into a short summary, a longer summary and a tap-to-answer quiz, running on a Raspberry Pi 5 with no internet.**

*Kalike* (ಕಲಿಕೆ) means "learning" in Kannada. It was built for the Namma AI Hackathon 2026 (Arm × IIIT Bangalore × NASSCOM), Problem Statement 1: *AI for Inclusive Education: Offline Smart Learning Assistant*.

Licences: see [NOTICE.md](NOTICE.md) (Built with Llama). New to the code? Start with [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md).

## The problem
Children from rural, low-income families who spend months in hospital fall behind at school. A long-stay ward has no teacher for their class and often no reliable internet. Cloud AI tutors need connectivity, accounts and money, and they send a child's data off the device. Kalike runs entirely on a small Arm board next to the bed.

## What it does
Paste a textbook passage and pick the child's class (1–10). In one command, fully on the device, Kalike:

- shows the **passage** with its key sentences highlighted;
- writes a **short summary** and a **longer summary** in simpler words, with the reading level of each;
- runs an **interactive quiz with no typing**: 2 multiple-choice questions (a/b/c) and 1 true/false, then a **bonus round** of at least 2 more when the passage allows. The multiple-choice options come from the passage itself, not from the AI;
- prints the **metrics**: model, inference time, time to first token, tokens/s, peak memory, model file size and the offline status;
- **saves everything automatically** (`data/event/passage_NN.txt` and `results/event/passage_NN.json`, numbered for you) and logs every run to `results/runs.jsonl`.

## Quick start (Raspberry Pi 5)
```bash
git clone https://github.com/A-shlesh/kalike-edge-ai.git kalike && cd kalike
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .
# download the 3 zips from the Releases page into this folder, then:
unzip kalike_runner_pi5.zip && unzip kalike_model_qwen3_1_7b.zip && unzip kalike_model_llama3_2_1b.zip
kalike preflight
kalike event
```
Full step-by-step setup is below.

## How it works: extract → write → check
```
 passage
   │
   ▼
 1. EXTRACT   TextRank (numpy, no model), paragraph-aware: picks the most central sentences,
   │          at least one per paragraph, skipping titles
   ▼
 2. WRITE     Small LLM through ExecuTorch (llama_main, XNNPACK, Arm KleidiAI kernels, CPU only):
   │          short summary, long summary, quiz candidates as JSON
   ▼
 3. CHECK     parse JSON (with auto-repair) → validate (counts, lengths, not copied, no titles)
   │          → grounding: every answer must be found in the passage (rapidfuzz partial_ratio ≥ 80)
   │          fail? retry with a reminder (temperature 0 → 0.3), then fall back to the next model
   ▼
 4. QUIZ      MCQ builder (no AI): distractors are other nouns/numbers from the same passage
   ▼
 terminal + saved files + results/runs.jsonl
```

| Module | Job |
|---|---|
| `kalike/extract.py` | TextRank key sentences |
| `kalike/prompts.py` | short prompts and chat templates per model family |
| `kalike/runner.py` | runs ExecuTorch `llama_main` as a subprocess, measures time and peak memory |
| `kalike/parse.py`, `kalike/validate.py` | JSON recovery, rule checks, grounding |
| `kalike/pipeline.py` | retries, fallback, long summary |
| `kalike/mcq.py`, `kalike/interactive.py` | multiple-choice builder and the tap-to-answer quiz |
| `kalike/cli.py` | `kalike event`, `run`, `bench`, `preflight` |
| `kalike/readability.py` | Flesch-Kincaid reading level (offline CMU dictionary in `vendor/`) |
| `kalike/netcheck.py` | offline check (reads the routing table, sends nothing) |

## Models
| Role | Model | Quantisation | `.pte` size |
|---|---|---|---|
| Lead | Qwen3-1.7B | 8da4w: 4-bit grouped weights, 8-bit dynamic activations | 1148.4 MB |
| Fallback | Llama 3.2 1B Instruct | SpinQuant INT4 | 1083.3 MB |

Models are set in `config.yaml`; the first entry under `models:` is the lead. The `.pte` files and the Pi 5 runner are too big for git, so they are attached to this repo's **[Releases](https://github.com/A-shlesh/kalike-edge-ai/releases)** page (checksums in `models/CHECKSUMS.txt`). To build them yourself instead, see [Build from source](#build-from-source).

## Raspberry Pi 5 setup (over Wi-Fi, from a laptop)
What we used: Raspberry Pi 5 (8 GB), Raspberry Pi OS 64-bit (Debian 13 trixie, Python 3.13), a microSD card, the official USB-C power supply, a laptop with WSL2 Ubuntu, and a phone hotspot that both devices join.

**1. Flash the SD card** with Raspberry Pi Imager: *Raspberry Pi OS (64-bit)*. In the customisation screen set the hostname (we used `kalike`), user `pi` and a password, the Wi-Fi name and password, and enable SSH.

**2. Connect from the laptop** (both devices on the same Wi-Fi):
```bash
ssh pi@kalike.local
```
If `.local` doesn't resolve, use the Pi's IP from the hotspot's device list: `ssh pi@<PI-IP>`. Optional, so it stops asking for a password:
```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
```
```bash
ssh-copy-id pi@<PI-IP>
```

**3. System packages (on the Pi):**
```bash
sudo apt update && sudo apt install -y git unzip python3-venv python3-dev python3-pip
```

**4. Get the code (on the Pi):**
```bash
cd ~ && git clone https://github.com/A-shlesh/kalike-edge-ai.git kalike
```

**5. Python environment (on the Pi):**
```bash
cd ~/kalike && python3 -m venv .venv && source .venv/bin/activate
```
```bash
pip install --upgrade pip && pip install -r requirements-dev.txt && pip install -e .
```
```bash
pytest -q
```

**6. Runner and models (on the Pi).** Download the three zips from the [Releases](https://github.com/A-shlesh/kalike-edge-ai/releases) page into `~/kalike`, then:
```bash
cd ~/kalike && unzip kalike_runner_pi5.zip && unzip kalike_model_qwen3_1_7b.zip && unzip kalike_model_llama3_2_1b.zip
```
```bash
chmod +x bin/host/llama_main && (cd models && sha256sum -c CHECKSUMS.txt)
```
All four lines should say `OK`. The runner zip puts `llama_main` in `bin/host/`, the models land in `models/`, and the Llama licence in `licenses/`.

**7. Speed and offline mode (on the Pi).** Set the CPU governor to performance (resets on reboot):
```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```
To go offline but keep SSH over the hotspot, remove the default route. Find the connection name with `nmcli -t -f NAME,DEVICE connection show --active`, then:
```bash
sudo nmcli connection modify <CONNECTION> ipv4.never-default yes ipv6.never-default yes && sudo nmcli connection up <CONNECTION>
```
Undo it later with `never-default no`.

**8. Check that everything is ready:**
```bash
kalike preflight
```
It checks the runner, model checksums, packages, free RAM, temperature, throttling, the governor and that the network is offline, then runs a one-word smoke test. Expect `READY`.

## How to run
Activate the environment first: `cd ~/kalike && source .venv/bin/activate`.

**Event mode, the one-command demo.** Paste the passage, type `END` on its own line, enter the class, then answer the quiz:
```bash
kalike event
```
Options: `--file passage.txt` (instead of pasting), `--name NAME`, `--short-only`, `--no-quiz`, `--use-cache`.

**One passage from a file:**
```bash
kalike run --passage data/passages/04.txt --grade 9 --interactive --long-summary
```
Add `--json` for machine-readable output, or `--no-passage` to hide the passage panel.

**All 10 test passages** (in the background, skipping finished ones):
```bash
nohup scripts/run_all.sh > pi_lessons.log 2>&1 &
```

**Other commands:** `kalike bench --quick` (model comparison), `python -m kalike.runner --model qwen3_17b --prompt "..."` (one raw call), `pytest -q` (242 tests, no model needed).

## Build from source
Only needed if you don't use the Releases files. All of this runs on a Linux laptop (we used WSL2 Ubuntu) with [ExecuTorch v1.6.0](https://github.com/pytorch/executorch):
- Runner for the Pi 5 (Docker cross-compile): `COMPILER=clang ./scripts/build_runner_pi.sh pi5`, then copy the output folder to `bin/host/` on the Pi.
- Qwen3-1.7B: `./scripts/export_qwen3_1_7b.sh` (needs `requirements-export.txt`).
- Llama 3.2 1B SpinQuant: `./scripts/download_llama_pte.sh` (pre-exported by the ExecuTorch community).

## Benchmarks (Raspberry Pi 5, real runs)
Raspberry Pi 5 8 GB, Raspberry Pi OS 64-bit (trixie), 4 threads, CPU governor `performance`, ExecuTorch v1.6.0 `llama_main` built with clang and KleidiAI. Every number below was copied from the Pi's own terminal output. Nothing was rounded or estimated. These Pi runs are not in `results/runs.jsonl`: the Pi was returned to the organisers after the event, before its log could be copied off, so the terminal output is the record.

**One short prompt per model** (`python -m kalike.runner`, "What is the capital of France? Answer in one word.", second run of each):

| Model | Answer | Wall time | Model load | Time to first token | Prefill | Decode | Peak RAM |
|---|---|---|---|---|---|---|---|
| qwen3_17b (8da4w) | Paris. | 4.093 s | 2.948 s | 0.287 s | 83.6237 tok/s | 11.236 tok/s | 1623.0 MB |
| llama32_1b (SpinQuant INT4) | Paris. | 2.988 s | 2.48 s | 0.241 s | 91.2863 tok/s | 13.4228 tok/s | 1359.1 MB |

**Full lessons** (summary + quiz, Qwen3-1.7B):

| Passage | Class | Summary: TTFT / speed / time | Quiz: TTFT / speed / attempts / time | End-to-end | Peak RAM | Reading level |
|---|---|---|---|---|---|---|
| 04 *The cell* | 9 | 2.304 s / 9.9 tok/s / 10.9 s | 8.283 s / 6.3 tok/s / 1 / 33.3 s | 44.3 s | 1624.0 MB | Class 6 → Class 3 |
| *Time management* (event passage_06) | 7 | 2.726 s / 9.6 tok/s / 21.5 s (2 attempts) | 8.539 s / 6.0 tok/s / 2 / 73.8 s | 123.3 s | 1637.0 MB | Class 14 → Class 9 (long summary: Class 7) |

Model load per step: 2.953 s / 2.945 s (passage 04) and 2.955 s / 2.961 s (passage_06). Quiz score in both runs: 3 out of 3.

**All 10 test passages** (`scripts/run_all.sh`, Qwen3-1.7B lead with Llama 3.2 1B fallback): **10/10 valid lessons.**

| Passage | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| End-to-end (s) | 97.9 | 65.9 | 80.0 | 50.4 | 183.7 | 118.2 | 47.9 | 50.5 | 91.0 | 118.7 |
| Summary attempts | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Quiz attempts | 3 | 1 | 2 | 1 | 4 | 3 | 1 | 1 | 1 | 3 |

Passage 05 needed the Llama fallback for its quiz. Passage 06's first quiz attempt was killed by a manual `pkill` during the run (exit -15), not by a model failure.

**Offline proof** (`ip route` and `ping` on the Pi, then `kalike preflight`): `ping: connect: Network is unreachable`, `✓ Network: OFFLINE (no default route)`, `✓ Smoke test: qwen3_17b: 'Paris.' in 4.1 s (load 2.944 s, first token 0.291 s, 11.6 tok/s, peak 1627.1 MB)`, `READY: 0 problem(s), 1 warning(s)`. The one warning was throttling (`get_throttled=0xe0000`, past heat or under-voltage).

## Honest limitations
- **English only.** In a Kannada test, `llama_main` printed broken characters, and Kannada needs several times more tokens.
- **The checks test words, not meaning.** A wrong statement built only from passage words can still pass grounding.
- **True/false answers are always True**, because a false statement can't be checked against the passage.
- **Speed depends on heat.** The Pi throttles when hot, so use the official power supply and a cooler.
- **Small models** sometimes break JSON or ignore rules. Retries, auto-repair and the fallback handle most of this, but not all.

## Credits
[ExecuTorch](https://github.com/pytorch/executorch) v1.6.0 (export, `llama_main`, XNNPACK backend), [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0), [Llama 3.2](https://www.llama.com/) by Meta (Llama 3.2 Community License), [XNNPACK](https://github.com/google/XNNPACK), Arm [KleidiAI](https://gitlab.arm.com/kleidi/kleidiai), [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz), [textstat](https://github.com/textstat/textstat), [NLTK](https://www.nltk.org/) with the CMU Pronouncing Dictionary, [rich](https://github.com/Textualize/rich), numpy, PyYAML, psutil. Test passages were written for this project.
