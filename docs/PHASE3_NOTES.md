# Phase 3 notes: extract, prompts, parse

## What was built
- `kalike/extract.py`: sentence splitter (abbreviations, initials, decimals, quoted speech, bullets, numbered lines, blank lines) + TextRank in numpy (TF-IDF → cosine graph → PageRank, damping 0.85, tol 1e-6). Keeps 5 sentences in original order (about half for short passages, all if under 3). Sentences under 5 words are picked only as a last resort: "Meena nodded." scored high on the shared name alone.
- `kalike/prompts.py`: Llama 3 and Qwen3 chat templates (multi-turn), summary prompt (key sentences + grade), quiz prompt (strict JSON, one question per type, one worked example).
- `kalike/parse.py`: JSON recovery without eval: code fences, chatter, single and smart quotes, trailing commas, Python literals, output cut off by max_new_tokens, bare lists, other key names; type normalisation and question numbering removal.
- Tests: 25+ parser cases, extraction on passages 01/06/08, prompt snapshots. 88 tests in total, about 2 s.

## Preview with real models (laptop, threads 4, temperature 0; logged in results/runs.jsonl)
Not the Phase 4 evaluation: there is no validator yet, and these are single runs.

**Summary, passage 01:** both Llama 3.2 1B and Qwen3-0.6B wrote 4 short, correct sentences.

**Quiz, first prompt version (worked example inside the request):** both models copied the example's Moon questions instead of quizzing the passage. Llama also closed its JSON wrongly (`}}` instead of `}]}`); the parser recovered it.

**Quiz, final version (worked example as an earlier user/assistant turn):**

| Model | 01 Photosynthesis | 06 Constitution | 10 Lantern story | Time per quiz |
|---|---|---|---|---|
| llama32_1b | About the passage; recall question malformed, true/false text is just "True" | 3 sensible questions; fill_blank answer wrong | Good recall and true/false; weak fill_blank | about 19 s |
| qwen3_06b | Still copied the Moon example | Vague questions, wrong types | Vague questions | about 13 s |
| qwen3_17b | All 3 correct | Recall and true/false correct; fill_blank has no blank | Wrong recall answer; only 2 questions | about 28 s |

## What this means for Phase 4
- The validator's grounding check and fallback are essential: no model is reliable on its own.
- Qwen3-0.6B looks too weak to be the fallback. Qwen3-1.7B quizzes best but is about 1.5× slower than Llama. Phase 4 should compare first-try pass rates before the fallback order is fixed.
- TextRank picks connected-looking lines in stories (08, 09) but can miss the main events, such as the broken leg or the 2003 accident. Watch story summaries in Phase 4.
