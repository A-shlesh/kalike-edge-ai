# Phase 9 notes: break it on purpose

All runs on the laptop (x86_64 WSL2, 4 threads), 2026-11-13. Every lesson and attempt is logged in `results/runs.jsonl`.

## 1. Torture passages (`tests/torture/`, `scripts/torture_run.py` → `results/phase9/torture/`)
Real `kalike run` with the normal fallback chain (Qwen3-1.7B → Llama 3.2 1B):

| Passage | Words | Valid? | Summary att. | Quiz att. | Fallback? | Crash? | Time |
|---|---|---|---|---|---|---|---|
| t1 very short | 54 | ✅ | 1 | 1 | no | no | 93.7 s |
| t2 very long | 444 | ✅ | 1 | 2 | no | no | 86.5 s |
| t3 numbers and dates | 211 | ✅ | 1 | 2 | no | no | 69.9 s |
| t4 bulleted list | 197 | ✅ | 1 | 4 | yes (1 question) | no | 127.3 s |
| t5 poem | 138 | ✅ | 2 | 2 | no | no | 68.4 s |
| t6 proper nouns | 208 | ✅ | 1 | 1 | no | no | 37.1 s |
| t7 table as text | 209 | ✅ | 5 | 2 | yes (summary) | no | 137.9 s |
| t8 smart quotes, ₹, °C | 193 | ✅ | 1 | 4 | yes (1 question) | no | 129.2 s |

**No crash and no traceback in any case.** The table's summary first came out as 17 "sentences" (table rows), so the validator rejected it and Llama wrote it instead.

Quality failures that **passed** the old checks, found by reading the output:
- t3: "When was the Quit India Movement launched?" → **"On 12 March 1930"**. That is wrong (it is the Salt March date); the right answer is 8 August 1942.
- t5: "What is the first word of the passage?" → "The".
- t7: true/false items written as questions ("Does water help carry nutrients…?").

## 2. Validator fixes (only kept because the 10-passage pass rate did not drop)
| New check | Catches |
|---|---|
| Recall answer must appear in the sentences the question is about (most shared content words, plus neighbours) | the Quit India / Salt March mix-up |
| Answer must contain a content word or a number | "The" |
| True/false item must be a statement, not a question | "Does water help…?" |

**Checked against every logged question before trusting it** (`scripts/compare_question_rules.py`, 243 distinct real questions):
- First version of the recall rule: 13 newly rejected, 4 of them correct answers. It ranked sentences with token_set_ratio, which favours short sentences, so it missed "This task was given to the Constituent Assembly…".
- After ranking by shared content words, and including every sentence tied for the best overlap: **6 newly rejected, all genuinely bad; 0 good questions rejected; 0 newly accepted.**

## 3. Pass rate on the 10 normal passages (lead model only, 1 repeat, 4 threads)
| | Valid lessons | First-try | Median end-to-end | Results file |
|---|---|---|---|---|
| Before (committed code) | 7/10 | 30% | 87.6 s | `results/results_20261113-032201.md` |
| After (new checks) | **7/10** | **30%** | 97.15 s | `results/results_20261113-034658.md` |

**Same pass rate.** Which passages fail differs: 07 failed after (all 3 attempts on the *old* "duplicate" check) and 10 passed after (on attempt 3). The new checks fired only once in the after run, so the difference is retry randomness at temperature 0.3, not the new rules.

## 4. Failure simulations (`scripts/failure_sims.py` → `results/phase9/failures/`)
Real `llama_main`; the real models are never modified (a truncated 20 MB copy is used for the corrupt case).

| Case | Preflight | `kalike run` | Traceback? |
|---|---|---|---|
| Missing model file | ✗ "missing: …does_not_exist.pte" | lead skipped with "model file … not found. Fix: …"; Llama gave a **valid lesson** | no |
| Wrong tokenizer (Llama's given to Qwen) | – | Qwen output garbage, rejected 3 times; Llama gave a **valid lesson** | no |
| Corrupted .pte (sha256 mismatch) | ✗ "sha256 does NOT match CHECKSUMS.txt (corrupted copy?)" | Qwen fails fast, falls back to Llama (lesson invalid in one run, valid in the other) | no |
| Timeout 1 s | – | every call stopped: "timed out after 1 s … Fix: raise generation.timeout_s" | no |

Fixes from the simulations:
- **llama_main prints no error at all for a truncated .pte** (exit code 1, only tokenizer log lines). The old message quoted an irrelevant INFO line; it now says "exited with code 1 without an error message. Most likely the model file is incomplete or corrupted… Fix: run `kalike preflight`".
- A failed step could report the model that crashed as "the model used". It now prefers an attempt that produced output.
- Preflight reads `models/CHECKSUMS.txt` next to the config it was given (repo and bundle alike), which is what made the checksum-mismatch simulation possible.

## Still open
- Story and poem summaries stay shallow (t5: "The sky becomes grey. The farmer looks up…").
- Summary meaning errors remain (t3: "In 1857, people in India stopped following the British").
- Quiz first-try pass is still 30%.

## 5. Speed-ups (2026-11-13, laptop, lead model only, 10 passages, 1 repeat, 4 threads)
Measured first: the quiz step took 84% of lesson time (2.3 calls per lesson × ~30 s each: 3.3 s load, 12.4 s to read a 697-token prompt, 12.8 s to write ~107 tokens).

Changes:
- the model writes **5 quiz candidates** and the pool keeps the best 3 valid ones;
- the quiz rules are stated once, in the system message (674 → 639 prompt tokens);
- auto-repair adds a missing `____` or `?`;
- the parser handles objects opened with `[`, which the new prompt triggered;
- opt-in result cache (`kalike run --use-cache`, labelled CACHED).

| | Valid lessons | First try | Median end-to-end | Quiz calls per lesson | Results file |
|---|---|---|---|---|---|
| Before | 7/10 | 30% | 97.15 s | 2.3 | `results/results_20261113-034658.md` |
| Speed-ups, without the parser fix | 6/10 | 30% | 74.0 s | 2.0 | `results/results_20261113-044449.md` |
| **Speed-ups + parser fix** | **8/10** | 30% | **68.1 s** | – | `results/results_20261113-050541.md` |

Kept: the pass rate went up, not down, and lessons are 30% faster. Keeping the model loaded between calls (13% of the time) was not attempted: it needs ExecuTorch's Python runtime on the Pi instead of `llama_main`.
