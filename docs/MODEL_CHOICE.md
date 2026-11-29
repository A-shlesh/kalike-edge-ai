# Model choice: Qwen3-1.7B leads, Llama 3.2 1B falls back

Decided 2026-11-12 from laptop runs (x86_64 WSL2, Intel Core 7 150U, 4 threads). **No Pi numbers yet**: re-check on the Pi 5 in Phase 7/10.

## 1. 10-passage bench, one model per lesson (no fallback)
Bench `20261112-143546-0936`, results in `results/results_20261112-150152.md`.

| Model | Lessons passed | Summary passed (first try) | Quiz passed (first try) | tok/s | End-to-end median | Peak RAM |
|---|---|---|---|---|---|---|
| llama32_1b (SpinQuant) | 4/10 | 10/10 (6) | 4/10 (0) | 16.75 | 74.55 s | 1631.7 MB |
| qwen3_17b (8da4w) | 6/10 | 10/10 (9) | 6/10 (3) | 13.8 | 94.25 s | 1942.85 MB |

The models fail on different passages: Llama passed 01, 05, 09, 10; Qwen3-1.7B passed 01, 03, 04, 06, 08, 10.

Most common quiz failures:
- **Llama:** answer not in the passage (19 attempts), fill_blank without exactly one blank (9), recall not phrased as a question (8).
- **Qwen3-1.7B:** wrong number of questions (8) and too few types (7).

## 2. Parser fix found by this bench
Qwen's "wrong number of questions" failures were broken JSON, not truncation (no attempt reached the 320-token limit). Example: `"answer": "the water cycle"]` where `}` belongs. `parse.py` now replaces mismatched closing brackets. Re-scoring the 52 logged quiz outputs with the fixed parser (`scripts/rescore_quiz.py 20261112-143546-0936`, no new model runs) gives:
- **Qwen3-1.7B: quiz 6/10 → 8/10**;
- **Llama: unchanged at 4/10**.

## 3. Decision
**Lead `qwen3_17b`, fallback `llama32_1b`** (config.yaml). Qwen3-1.7B quizzes and summarises better. Llama is faster per token and passed two of the passages Qwen failed (05, 09). Qwen3-0.6B stays out of the chain (Phase 4: 1 valid question in 3 lessons).

## 4. Confirmation: full pipeline (with fallback) on all 10 passages
`kalike run --json` per passage; outputs in `results/chain10/`.

| | Result |
|---|---|
| Lessons passed | **10/10** |
| Passed first try (summary and quiz) | 3/10 (01, 03, 04) |
| Quizzes needing a Llama question | 4/10 (05, 06, 07, 09; 1 question each) |
| End-to-end time | 36.1–156.6 s, median 98.5 s |

## 5. Errors that passed every check (found by reading the output)
- **09 summary: "She was the first Indian in space."** False: the passage says Rakesh Sharma was the first Indian in space; Kalpana Chawla was the first woman of Indian origin. Every word is in the passage, so the word-overlap support check cannot catch it.
- **10 recall:** "When did Ravi light the lantern?" → "one night in July, it rained harder than Ravi had ever seen." This is a real sentence from the passage, but it does not answer the question.
- **07 summary** starts "This rain comes from…", which refers back to nothing.
- **05** quiz has two true/false questions; all true/false answers are "True" by design.

These are the open quality problems for Phase 9: checking meaning rather than words is the hard part.
