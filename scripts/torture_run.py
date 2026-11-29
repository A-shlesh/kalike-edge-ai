"""Run `kalike run --json` on every torture passage and report what happened.

Usage: python scripts/torture_run.py [OUT_DIR]      (default results/phase9/torture)
For each passage: valid lesson?, attempts, fallback used?, crash/traceback?, time. Saves each JSON
and stderr, plus summary.txt. Uses the real pipeline (with fallback), exactly as a user would.
"""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TORTURE = ROOT / "tests" / "torture"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "phase9" / "torture"
out.mkdir(parents=True, exist_ok=True)
grades = yaml.safe_load((TORTURE / "grades.yaml").read_text())
lines = []
for name, grade in grades.items():
    p = subprocess.run([str(ROOT / ".venv/bin/kalike"), "run", "--passage", str(TORTURE / name), "--grade", str(grade),
                        "--json"], capture_output=True, text=True, cwd=ROOT)
    stem = Path(name).stem
    (out / f"{stem}.json").write_text(p.stdout)
    (out / f"{stem}.stderr").write_text(p.stderr)
    crash = "Traceback" in p.stderr or "Traceback" in p.stdout
    try:
        d = json.loads(p.stdout)
        lesson, m = d["lesson"], d["metrics"]
        fallback = any(x != m["models"][0] for x in m["question_models"]) or len(m["models"]) > 1 or bool(lesson["fallback_log"])
        line = (f"{stem:22} exit={p.returncode} {'VALID' if m['passed'] else 'INVALID':7} summary att {m['summary']['attempts']}, "
                f"quiz att {m['quiz']['attempts']}, models {m['models']}, fallback {'yes' if fallback else 'no'}, "
                f"crash {'YES' if crash else 'no'}, {m['end_to_end_s']} s, run {m['run_id']}")
    except (json.JSONDecodeError, KeyError) as e:
        line = f"{stem:22} exit={p.returncode} NO JSON OUTPUT ({e}); crash {'YES' if crash else 'no'}; stderr: {p.stderr[-300:]!r}"
    print(line, flush=True)
    lines.append(line)
(out / "summary.txt").write_text("\n".join(lines) + "\n")
