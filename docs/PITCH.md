# 2-minute pitch

**Before you start:** the Pi 5 is on, Wi-Fi is off, a terminal is open in `~/kalike_bundle`, and **the full `./kalike.sh preflight` has shown READY within the last few minutes**. Its smoke test loads the model, so the file is in the disk cache. On the laptop a cold model load took 61.3 s; warm loads took about 3.4 s. A lesson takes tens of seconds or more (36.6–156.6 s on the laptop; the Pi 5 has not been measured yet), which is longer than the 60-second demo slot. So **start `./demo.sh` as you begin speaking**: the output is ready by the time you reach the demo. Use passage 04 (the cell, Class 9), which passed first try on the laptop.

Replace every `[PI5: …]` below with the real Pi 5 number from `results/runs.jsonl` / `results/results_*.md` before the event. **Never say a laptop number as a Pi number.**

---

**0:00–0:20 · Problem** *(press Enter on `./demo.sh` first)*
> "A child from a rural family who spends months in hospital falls behind at school. The textbook can come to the ward; the teacher can't, and there's usually no internet. Kalike, Kannada for 'learning', is a study companion that runs entirely on this Raspberry Pi. No cloud, no account, nothing leaves the device."

**0:20–1:20 · Live demo, Wi-Fi off** *(point at the screen)*
> "Wi-Fi is off: the header says OFFLINE. I gave it one page of a Class 9 science textbook, 'The cell'.
> First it picks the key sentences itself, without AI, using TextRank. Then a small language model, Qwen3 with 1.7 billion parameters compressed to 4-bit, rewrites them for the child's class: here is the summary. Reading level: Class 6 down to Class 4.
> Then three questions: recall, fill in the blank, true or false. The answers are in a separate key, so the child tries first.
> Every answer is checked against the passage before it is shown. If a check fails, Kalike retries, and if needed switches to a second model."

**1:20–1:45 · Numbers** *(the METRICS table on screen)*
> "Model file: 1.1 gigabytes. Peak memory: [PI5: peak RAM] megabytes, so it fits a 4 GB Pi. This lesson took [PI5: end-to-end s] seconds on the Pi 5, at [PI5: tok/s] tokens per second. On our 10 test passages the full pipeline produced 10 out of 10 valid lessons. Everything is logged with timestamps, so these numbers come from real runs."

**1:45–2:00 · Impact**
> "For the child that means: read the short version, try three questions, check, and go back to the book only where they got it wrong. Learning practice in a ward, on a small low-cost computer, with no internet."

---

## Likely judge questions (short, honest answers)

**1. Why on the edge instead of the cloud?**
Hospital wards in rural areas often have no reliable internet; a child's school work and questions stay on the device; and there is no per-use cost. The brief also requires no cloud inference, which Kalike meets: the network check reads the routing table only, and the demo runs with Wi-Fi off.

**2. Why this model?**
We measured it. On 10 passages, with one model per lesson, Qwen3-1.7B produced 6/10 valid lessons and Llama 3.2 1B 4/10. After a parser fix, re-scoring the same outputs gives Qwen 8/10. With Qwen leading and Llama as fallback, we got 10/10 valid lessons. Qwen3-0.6B was faster but produced 1 valid question in 3 lessons, so it is not used. Peak RAM was about 1.9 GB on the laptop.

**3. What is quantisation?**
Storing the model's numbers with fewer bits. Qwen3-1.7B has 1.7 billion weights; at 16 bits each that is about 3.4 GB. We export it with 4-bit weights and 8-bit activations ("8da4w"), so the file is 1148 MB and fits in a Pi's memory. ExecuTorch's XNNPACK backend runs those 4/8-bit operations with Arm CPU instructions.

**4. How do you stop hallucinations?**
Three layers: (1) **extract-then-write**: the model only rewrites sentences we picked from the passage; (2) **validation**: every quiz answer is fuzzy-matched against the passage, fill-in-the-blank answers must be the missing word, and summary sentences must use the passage's words; (3) **retry and fallback** when a check fails. Honest limit: the checks test words, not meaning. A summary once said "She was the first Indian in space", which is false, and it passed. Meaning-level checking is our next step.

**5. What happens on a worse Pi?**
We target the Pi 5. On weaker hardware the same code runs, just slower. Every model call has a 300-second timeout, a failed call falls back to the second model, and `kalike preflight` warns about low RAM, heat, throttling and the CPU governor before the demo. A smaller model (Qwen3-0.6B) would be faster but writes much worse quizzes.

**6. What's next?**
Meaning-level answer checking (catching wrong facts made of correct words); fewer retries, by making the quiz pass on the first try more often; Pi 5 tuning (choosing between our two runner builds, with and without Arm KleidiAI kernels); and Kannada, which first needs a fix in how the runner prints Kannada characters.
