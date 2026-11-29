"""List logged questions whose verdict changes between the committed validator (git HEAD) and the
working copy. Re-checks real model outputs only; no model runs.

Usage: python scripts/compare_question_rules.py
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kalike.config import load_config  # noqa: E402
from kalike.parse import parse_quiz  # noqa: E402
from kalike import validate as new  # noqa: E402

old_src = subprocess.run(["git", "show", "HEAD:kalike/validate.py"], capture_output=True, text=True, cwd=ROOT).stdout
tmp = Path(tempfile.mkdtemp()) / "validate_old.py"
tmp.write_text(old_src)
spec = importlib.util.spec_from_file_location("kalike.validate_old", tmp)
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old  # dataclasses need the module registered
spec.loader.exec_module(old)

cfg = load_config()
passage_files = {p.stem: p for p in list((ROOT / "data/passages").glob("*.txt")) + list((ROOT / "tests/torture").glob("*.txt"))}
seen, newly_rejected, newly_accepted, total = set(), [], [], 0
for line in (ROOT / "results/runs.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r.get("phase") != "4-pipeline-quiz" or r.get("passage_id") not in passage_files:
        continue
    passage = passage_files[r["passage_id"]].read_text()
    for q in parse_quiz(r.get("text", "")).questions:
        key = (r["passage_id"], q.type, q.q, q.answer)
        if key in seen:
            continue
        seen.add(key)
        total += 1
        before = [c for c, _ in old.question_issues(q, passage, cfg.thresholds)[0]]
        after = [c for c, _ in new.question_issues(q, passage, cfg.thresholds)[0]]
        if not before and after:
            newly_rejected.append((r["passage_id"], q, after))
        elif before and not after:
            newly_accepted.append((r["passage_id"], q, before))

print(f"{total} distinct logged questions re-checked")
print(f"\nACCEPTED before, REJECTED now: {len(newly_rejected)}")
for pid, q, codes in newly_rejected:
    print(f"  {pid} [{q.type}] {q.q!r} -> {q.answer!r}  {codes}")
print(f"\nREJECTED before, ACCEPTED now: {len(newly_accepted)}")
for pid, q, codes in newly_accepted:
    print(f"  {pid} [{q.type}] {q.q!r} -> {q.answer!r}  (was {codes})")
