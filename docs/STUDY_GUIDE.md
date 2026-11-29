# Study guide: how Kalike works, in reading order

Kalike turns one textbook passage into a short summary and a 3-question quiz, offline, with a small language model running through ExecuTorch. Read the files in this order: each one builds on the one before.

## 1. The big picture (15 minutes)
1. `README.md`: what it does, the architecture diagram (extract → write → check), results and limitations.
2. `README.md` → "Honest limitations": the project's rules in short (no invented numbers, offline only, tests for everything).
3. `docs/IMPACT.md`: who it is for, with one real example.

## 2. The code, in the order a lesson flows through it
| Step | File | What to look for |
|---|---|---|
| Settings | `config.yaml`, `kalike/config.py` | the model chain (Qwen3-1.7B, then Llama 3.2 1B), thresholds |
| 1. Extract | `kalike/extract.py` | the sentence splitter; TextRank = TF-IDF + cosine similarity + PageRank, in numpy |
| 2. Prompts | `kalike/prompts.py` | chat templates; why the worked example is a separate earlier turn |
| 3. Run the model | `kalike/runner.py` | calling the C++ `llama_main`, timeouts, memory polling, parsing its stats line |
| 4. Read the output | `kalike/parse.py` | recovering JSON from messy model output, without `eval` |
| 5. Check | `kalike/validate.py` | grounding (is the answer really in the passage?), the question pool, auto-repair |
| 6. Orchestrate | `kalike/pipeline.py` | retries with reminders, fallback to the second model |
| Show and measure | `kalike/cli.py`, `metrics.py`, `readability.py`, `netcheck.py` | the screen, the logged numbers, reading level, the offline check |
| Device checks | `kalike/preflight.py` | everything checked before a demo |
| Benchmark | `kalike/bench.py` | medians, pass rates, results tables |
| Cache | `kalike/cache.py` | showing a saved lesson, always labelled CACHED |

## 3. How it was built and tested (the interesting decisions)
Read `docs/PHASE1_NOTES.md` → `PHASE3_NOTES.md` → `PHASE4_NOTES.md` → `MODEL_CHOICE.md` → `PHASE7_NOTES.md` → `PHASE9_NOTES.md`. Each one records what broke and why the fix was chosen, for example:
- the small model copied the worked example's "Moon" questions;
- a hidden internet download was found inside a library;
- a compiler crash forced a switch to clang;
- the checker caught the model giving the Salt March date as the Quit India date.

The tests (`tests/`, 187 of them, no model needed) are worth reading too: `tests/test_parse.py` is a catalogue of real broken model outputs.

## 4. Run it yourself
**Tests only** (any Linux/WSL machine with Python 3.11+, a few minutes, no model):
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt && pytest -q
```
**Real lessons on a laptop:** follow "Setup and run → Laptop" in `README.md`. You need about 4 GB of disk space for the models and the ExecuTorch build, and about 30 minutes.

**On a Raspberry Pi 5:** ask for the Pi bundle (`kalike_bundle.tar.gz`, 2.1 GB, models included) and follow `docs/RUN_ON_PI.md`. Its models come with their licences (see `NOTICE.md`).

## 5. Things to try
- Run `kalike run` on your own textbook paragraph and read the result as a picky student would.
- Change `thresholds.grounding` in `config.yaml` and see which questions get through.
- Read `results/runs.jsonl`: every prompt, raw model output and validation report is logged there.
