"""Re-score logged quiz attempts with the CURRENT parser and validator (no model runs).

Usage: python scripts/rescore_quiz.py BENCH_ID
Replays each lesson's quiz attempts in their original order, with the same question pool the pipeline
uses, and compares the logged result with what the current code would decide. It only re-reads
outputs that were really generated; it cannot tell what a retry prompt would have produced
differently, so it is an estimate of the parser/validator change, not a new benchmark.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kalike.config import load_config  # noqa: E402
from kalike.parse import parse_quiz  # noqa: E402
from kalike.validate import QuestionPool, repair_question, validate_quiz  # noqa: E402

bench_id = sys.argv[1]
cfg = load_config()
rows = [json.loads(line) for line in Path("results/runs.jsonl").read_text().splitlines()]
attempts = [r for r in rows if r.get("bench_id") == bench_id and r["phase"] == "4-pipeline-quiz"]
lessons: dict[str, list[dict]] = {}
for a in attempts:
    lessons.setdefault(a["run_id"], []).append(a)

summary: dict[str, list[int]] = {}
for run_id, atts in lessons.items():
    atts.sort(key=lambda a: a["attempt_total"])
    model, pid = atts[0]["model"], atts[0]["passage_id"]
    passage = Path(f"data/passages/{pid}.txt").read_text()
    pool = QuestionPool(passage, cfg.thresholds)
    new_pass_at = None
    for a in atts:
        parsed = parse_quiz(a["text"])
        if parsed.error:
            continue
        questions = [repair_question(q) for q in parsed.questions]
        if validate_quiz(questions, passage, cfg.thresholds).passed:
            new_pass_at = a["attempt"]
            break
        pool.add(questions, model)
        assembled = pool.assemble()
        if assembled and validate_quiz(assembled, passage, cfg.thresholds).passed:
            new_pass_at = a["attempt"]
            break
    old_pass = any(a["validation"]["passed"] for a in atts)
    s = summary.setdefault(model, [0, 0, 0, 0])
    s[0] += 1
    s[1] += old_pass
    s[2] += new_pass_at is not None
    s[3] += new_pass_at == 1
    print(f"{pid} {model:11} logged {'pass' if old_pass else 'FAIL'} -> now "
          f"{'pass at attempt ' + str(new_pass_at) if new_pass_at else 'FAIL'}")

for model, (n, old, new, first) in summary.items():
    print(f"{model}: quiz pass {old}/{n} logged -> {new}/{n} re-scored (first try {first}/{n})")
