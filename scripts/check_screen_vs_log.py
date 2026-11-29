"""Check that every number in the METRICS part of a saved `kalike run` screen is in runs.jsonl.

Usage: python scripts/check_screen_vs_log.py results/phase5/run_01.txt
Finds the run id printed on screen, loads that lesson record from results/runs.jsonl, and lists
any number shown in the metrics section that the record does not contain.
"""
import json
import re
import sys
from pathlib import Path

screen = Path(sys.argv[1]).read_text()
run_id = re.search(r"as run ([0-9a-f]{12})", screen).group(1)
records = [json.loads(line) for line in Path("results/runs.jsonl").read_text().splitlines()]
record = next(r for r in records if r.get("run_id") == run_id and r.get("phase") == "5-lesson")
metrics_part = screen[screen.index("METRICS"):screen.index("Logged to")]
shown = re.findall(r"\d+(?:\.\d+)?", metrics_part)
logged = set(re.findall(r"\d+(?:\.\d+)?", json.dumps(record)))
missing = [n for n in shown if n not in logged]
print(f"run {run_id}: {len(shown)} numbers on screen, {len(shown) - len(missing)} found in runs.jsonl")
if missing:
    print("NOT in runs.jsonl:", missing)
    sys.exit(1)
print("OK: every number on screen is in the log record.")
