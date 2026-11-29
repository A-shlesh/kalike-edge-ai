"""Print the real numbers for the [PI5: ...] slots in docs/PITCH.md, from results/runs.jsonl.

Usage (in the bundle on the Pi, or in the repo):  python3 scripts/pitch_numbers.py [--host pi5] [--passage 04]
Uses the most recent `kalike run` lesson ("5-lesson" record) on that host and passage. Prints nothing it
cannot find in the log. Pure standard library, so it also runs before ./setup_pi.sh.
"""
import argparse
import json
import sys
from pathlib import Path


def latest_lesson(log: Path, host: str, passage: str | None) -> dict | None:
    """The newest VALID lesson for `host` (and `passage`, if given); the newest invalid one only if no valid
    one exists (failure simulations and aborted runs are logged too)."""
    best: dict[bool, dict] = {}
    for line in log.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("phase") == "5-lesson" and r.get("host") == host and (passage is None or r.get("passage_id") == passage):
            ok = bool(r.get("passed"))
            if ok not in best or r["timestamp"] > best[ok]["timestamp"]:
                best[ok] = r
    return best.get(True) or best.get(False)


def slots(r: dict) -> dict[str, str]:
    """The pitch slot values, formatted as they should be spoken."""
    speeds = [r[s]["decode_tok_s"] for s in ("summary", "quiz") if r.get(s, {}).get("decode_tok_s")]
    return {
        "peak RAM": f"{r['peak_rss_mb']:.0f}",
        "end-to-end s": f"{r['end_to_end_s']:.0f}",
        "tok/s": f"{min(speeds):.1f}–{max(speeds):.1f}" if len(speeds) == 2 else (f"{speeds[0]:.1f}" if speeds else "n/a"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="pi5")
    ap.add_argument("--passage", default="04", help="passage id, e.g. 04 (default: the demo passage)")
    ap.add_argument("--log", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "runs.jsonl")
    args = ap.parse_args(argv)
    if not args.log.is_file():
        print(f"No log at {args.log}. Run a lesson first: ./kalike.sh run --passage data/passages/04.txt --grade 9")
        return 1
    r = latest_lesson(args.log, args.host, args.passage)
    if r is None:
        print(f"No '{args.host}' lesson for passage {args.passage} in {args.log}. "
              f"Run: ./kalike.sh run --passage data/passages/{args.passage}.txt --grade <class>")
        return 1
    print(f"From run {r['run_id']} ({r['timestamp']}, host {r['host']}, passage {r['passage_id']}, "
          f"models {', '.join(r['models'])}, {'VALID' if r['passed'] else 'NOT VALID'} lesson):")
    for name, value in slots(r).items():
        print(f"  [PI5: {name}]  ->  {value}")
    if not r["passed"]:
        print("  Warning: this lesson did not pass validation; consider re-running before quoting it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
