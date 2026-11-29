# Impact

## The barrier
A child from a rural, low-income family who is admitted for weeks or months misses school at exactly the age when falling behind compounds. The textbook can come to the hospital; the teacher cannot. Parents are often not able to explain a Class 8 science chapter, and a children's ward rarely has dependable internet. Cloud tutors would also need accounts, data plans and sending the child's work off the device.

## The learner
Picture a Class 9 student in a long-stay ward with the science textbook open at "The cell". They can read the words, but a dense 260-word page with terms like *selectively permeable* and *organelles* is hard to get through alone, and there is nobody to ask "what is the main idea?" or "did I understand it?"

Kalike gives them both halves of what a teacher does with a passage: **a simpler retelling, then a quick check**, on a small offline device beside the bed, with no internet, no account and no data leaving the device.

## One worked example (real output)
Run `b5b0b8aabfcb`, 2026-11-12, **host: laptop** (not yet a Pi), model Qwen3-1.7B 8da4w, 36.6 s end-to-end, 1942.8 MB peak RAM. Logged in `results/runs.jsonl`; the full output is in `results/chain10/04.json`.

**Passage excerpt** (`data/passages/04.txt`, *The cell*, Class 9):
> The cell membrane is the thin outer covering of the cell. It allows only some substances to enter and leave the cell, so it is called a selectively permeable membrane. Inside the membrane is a jelly-like substance called cytoplasm. Many tiny structures called organelles are found in the cytoplasm.

**Kalike's summary:**
> The cell membrane is a thin layer around the cell. Plant cells have a strong wall outside the membrane. This wall is made of a material called cellulose. Plant cells have one big empty space, while animal cells have smaller ones.

The reading level drops from **Class 6 to Class 4** (Flesch-Kincaid 6.1 → 4.2), from 264 words to 41, and from 12.0 to 10.2 words per sentence.

**One question the child can now answer alone:**
> The cell has a jelly-like substance called ____.
>
> Answer key: **cytoplasm** (grounding 88.0: the answer is checked against the passage)

The child reads the short version, tries the three questions, checks the answer key, and goes back to the textbook paragraph only when they get one wrong. They practise recall without needing an adult who knows the subject.

## What this example does not show
- It is a laptop run. On a Raspberry Pi 5 the same lesson will take longer; this has not been measured yet.
- This lesson passed on the first try. 7 of the 10 test lessons needed 2–4 quiz attempts (median 98.5 s per lesson on the laptop).
- The checks are word-based. In another lesson a summary sentence was wrong but passed (see the README's "Honest limitations"), so Kalike supports the textbook and does not replace it.
