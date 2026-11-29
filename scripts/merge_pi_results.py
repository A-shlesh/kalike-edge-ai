"""On the LAPTOP: merge the Pi's results/runs.jsonl into the repo's, then write a new results file with
one table per host (laptop AND pi5), ready to copy into the README.

Usage: python scripts/merge_pi_results.py /media/<stick>/kalike_bundle/results/runs.jsonl
Records already present (same JSON line) are skipped, so it is safe to run twice. The Pi's lesson
JSON (results/event_lesson.json) is copied too if it sits next to the given runs.jsonl.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kalike.bench import RESULTS_DIR, _new_results_path, latest_bench_per_host, results_markdown  # noqa: E402

LOG = ROOT / "results" / "runs.jsonl"


def merge(pi_log: Path, log: Path = LOG) -> tuple[int, int]:
    """Append the Pi lines not already in `log`. Returns (added, skipped)."""
    existing = set(log.read_text().splitlines()) if log.is_file() else set()
    added = skipped = 0
    with log.open("a") as out:
        for line in pi_log.read_text().splitlines():
            if not line.strip():
                continue
            if line in existing:
                skipped += 1
                continue
            out.write(line + "\n")
            existing.add(line)
            added += 1
    return added, skipped


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not Path(argv[0]).is_file():
        print(__doc__)
        return 2
    pi_log = Path(argv[0])
    added, skipped = merge(pi_log)
    print(f"merged {added} new records into {LOG} ({skipped} already there)")
    event = pi_log.parent / "event_lesson.json"
    if event.is_file():
        shutil.copy2(event, ROOT / "results" / "event_lesson.json")
        print(f"copied {event.name} -> results/")
    by_host = latest_bench_per_host(LOG)
    if not by_host:
        print("no bench runs in the log yet (run ./kalike.sh bench --quick on the Pi)")
        return 0
    out = _new_results_path(RESULTS_DIR)
    out.write_text(results_markdown(by_host, note="Merged from the Raspberry Pi log."))
    print(f"wrote {out} with tables for: {', '.join(by_host)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
