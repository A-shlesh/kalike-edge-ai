# Phase 4 notes: validator and full pipeline

## What was built
- `kalike/validate.py`
  - **Summary:** 2–6 sentences, none over 25 words, not empty, not mostly copied (rapidfuzz ratio ≥ 95 against a passage sentence), and every sentence **supported** (≥ 50% of its content words appear in the passage).
  - **Quiz:** exactly 3 questions, 2+ types, no duplicates (same wording in any order, same type and answer, or the same number/date tested twice).
  - **Each question:** has text and an answer; 3–35 words; recall questions end with "?" and their answer does not just repeat the question; fill_blank has exactly one `____`; answers at most 12 words; true/false must be a TRUE statement.
  - **Grounding** (rapidfuzz, threshold 80): recall = the answer; true/false = the statement; fill_blank = the lower of how well the question matches its source sentence (token_set_ratio) and how well the answer matches the words that question leaves out. So a wrong word that appears elsewhere in the passage, or elsewhere in the same sentence, fails.
- `kalike/pipeline.py`: extract → summary → validate → quiz → parse → validate.
  - Each step: up to 3 attempts per model (1 + 2 retries). Retries add a reminder built from the failed checks and use `retry_temperature` 0.3, because at temperature 0 the same prompt gives the same output.
  - Then the step falls back to the next model. A crash or timeout skips straight to the next model.
  - **Question pool:** valid questions from every attempt (and model) are kept, and a quiz passes once 3 distinct valid questions of 2+ types exist. Each question is still fully validated; the lesson records which model wrote each one.
  - Every attempt is logged to `results/runs.jsonl` with the prompt, raw output, validation report and stats.
- 129 tests, about 2 s, MockRunner only.

## Changes made because of real runs
| Real problem seen | Change |
|---|---|
| 2 of 3 lessons failed: every quiz attempt had 1–2 good questions, never 3 | Question pool across attempts |
| Summary added "is still in effect today" (not in the passage) | Summary support check |
| A recall "question" that was a statement | Recall must end with "?" |
| Fill-in-the-blank with two blanks; "neem" asked twice | Exactly one blank; duplicate = same type and answer |
| Qwen3-0.6B fallback added 1 valid question in 3 lessons | **Fallback is now Qwen3-1.7B**; 0.6B moved to extra_models |
| "What is the process…?" answered "Green plants make their own food" | Recall answer must not mostly repeat the question |
| 1947 tested twice (recall + true/false) | Same number/date twice = duplicate |

## Final run (laptop x86, WSL2, 4 threads; lead llama32_1b → fallback qwen3_17b)
Outputs: `results/phase4/lesson_{01,06,08}.txt`; every attempt is in `results/runs.jsonl`.

| Passage | Lesson | Summary attempts | Quiz attempts | Quiz written by | Total time | Peak RAM |
|---|---|---|---|---|---|---|
| 01 Photosynthesis (Class 6) | PASSED | 1 | 3 | llama32_1b ×3 | 63.2 s | 1632 MB |
| 06 Constitution (Class 8) | PASSED | 2 | 4 | llama32_1b ×2, qwen3_17b ×1 | 103.4 s | 1943 MB |
| 08 Library trolley (Class 5) | PASSED | 1 | 2 | llama32_1b ×3 | 45.4 s | 1632 MB |

First-try pass rate: summaries 2/3, quizzes 0/3.

## Honest weaknesses (still true after the fixes)
1. **No quiz passed on the first try.** Every quiz was assembled from 2–4 attempts. That costs time: quiz generation took 37–86 s on the laptop and will take several times longer on a Pi.
2. **All true/false answers are "True".** This is by design (a false statement cannot be checked against the passage), but a child can learn to always answer True. Passage 01 also has two true/false questions and no recall question, which the rules allow (2+ types).
3. **The validator checks that answers come from the passage, not that they are the best answer.** The "Green plants make their own food" case was caught by a specific rule; other wrong-but-present answers can still pass.
4. **Story summaries miss the main events.** Passage 08's summary never mentions the broken leg, learning to read or the eleven books: TextRank picked connected-looking lines. Science and civics summaries are good.
5. **The summary support check is word-based.** "It was created on 26 January 1950" (the passage says "came into force") would pass, because every word is in the passage.
6. **Questions sometimes test side facts:** passage 06 asks about independence in 1947, not the Constitution's main ideas.
