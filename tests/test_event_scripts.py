"""Tests for the event-day helpers (pitch_numbers.py, merge_pi_results.py) on synthetic logs."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lesson(host, pid, ts, ram=1900.0, e2e=150.0, passed=True):
    return {"phase": "5-lesson", "host": host, "passage_id": pid, "timestamp": ts, "run_id": ts[-6:],
            "models": ["qwen3_17b"], "passed": passed, "peak_rss_mb": ram, "end_to_end_s": e2e,
            "summary": {"decode_tok_s": 6.2}, "quiz": {"decode_tok_s": 5.1}}


def test_pitch_numbers_uses_latest_pi5_lesson_for_the_passage(tmp_path, capsys):
    pn = load("pitch_numbers")
    log = tmp_path / "runs.jsonl"
    rows = [lesson("laptop", "04", "2026-11-12T10:00:00"), lesson("pi5", "04", "2026-11-14T09:00:00", e2e=210),
            lesson("pi5", "04", "2026-11-14T10:00:00", ram=1987.4, e2e=180.4), lesson("pi5", "01", "2026-11-14T11:00:00")]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert pn.main(["--log", str(log)]) == 0
    out = capsys.readouterr().out
    assert "[PI5: peak RAM]  ->  1987" in out and "[PI5: end-to-end s]  ->  180" in out
    assert "[PI5: tok/s]  ->  5.1–6.2" in out and "2026-11-14T10:00:00" in out


def test_pitch_numbers_prefers_a_valid_lesson(tmp_path, capsys):
    pn = load("pitch_numbers")
    log = tmp_path / "runs.jsonl"
    rows = [lesson("pi5", "04", "2026-11-14T10:00:00", e2e=180), lesson("pi5", "04", "2026-11-14T12:00:00", e2e=4, passed=False)]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    pn.main(["--log", str(log)])
    out = capsys.readouterr().out
    assert "[PI5: end-to-end s]  ->  180" in out and "Warning" not in out


def test_pitch_numbers_refuses_without_pi_data(tmp_path, capsys):
    pn = load("pitch_numbers")
    log = tmp_path / "runs.jsonl"
    log.write_text(json.dumps(lesson("laptop", "04", "2026-11-12T10:00:00")) + "\n")
    assert pn.main(["--log", str(log)]) == 1
    assert "No 'pi5' lesson" in capsys.readouterr().out


def test_merge_skips_duplicates(tmp_path):
    mp = load("merge_pi_results")
    repo_log, pi_log = tmp_path / "repo.jsonl", tmp_path / "pi.jsonl"
    a, b, c = (json.dumps(lesson(h, "04", t)) for h, t in
               [("laptop", "2026-11-12T10:00:00"), ("pi5", "2026-11-14T10:00:00"), ("pi5", "2026-11-14T11:00:00")])
    repo_log.write_text(a + "\n" + b + "\n")
    pi_log.write_text(b + "\n" + c + "\n")
    assert mp.merge(pi_log, repo_log) == (1, 1)
    assert mp.merge(pi_log, repo_log) == (0, 2)            # safe to run twice
    assert repo_log.read_text().splitlines() == [a, b, c]
