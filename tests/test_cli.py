"""CLI, metrics, readability and network-check tests. No model needed (MockRunner + fake files)."""
import json
import re
import textwrap
from pathlib import Path

import pytest
from rich.console import Console

import kalike.cli as cli
from kalike.config import load_config
from kalike.metrics import lesson_metrics
from kalike.netcheck import NetStatus, network_status
from kalike.pipeline import run
from kalike.readability import reading_stats
from kalike.runner import MockRunner

ROOT = Path(__file__).resolve().parent.parent
PASSAGE_FILE = ROOT / "data" / "passages" / "01.txt"
PASSAGE = PASSAGE_FILE.read_text()
SUMMARY_OK = ("Plants make their own food. They need sunlight, water and carbon dioxide. "
              "Leaves turn these into a sugar called glucose.")
QUIZ_OK = json.dumps({"questions": [
    {"type": "recall", "q": "What is the green pigment in leaves called?", "answer": "chlorophyll"},
    {"type": "fill_blank", "q": "Carbon dioxide enters the leaves through tiny pores called ____.", "answer": "stomata"},
    {"type": "true_false", "q": "Plants are called producers because they make food.", "answer": "True"},
]})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A config with a fake binary and dummy model files; the pipeline uses a MockRunner."""
    (tmp_path / "llama_main").write_text("#!/bin/sh\n")
    (tmp_path / "llama_main").chmod(0o755)
    (tmp_path / "m.pte").write_bytes(b"x" * (3 * 2**20))
    (tmp_path / "tok").write_text("t")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(textwrap.dedent("""
        runner:
          binary: llama_main
          flags: {model: a, tokenizer: b, prompt: c, max_new_tokens: d, temperature: e, threads: f}
        models:
          - {name: lead, family: llama3, pte: m.pte, tokenizer: tok, quantisation: spinquant}
        generation: {threads: 4, temperature: 0, retry_temperature: 0.3}
        pipeline: {retries: 2}
    """))
    mock = MockRunner({"Rewrite this text": SUMMARY_OK, "Make a quiz": QUIZ_OK}, name="lead")
    real_run = run
    monkeypatch.setattr(cli, "run", lambda *a, **k: real_run(*a, runners={"lead": mock}, log_path=None, **k))
    logged = []
    monkeypatch.setattr(cli, "write_metrics", logged.append)
    monkeypatch.setattr(cli, "network_status", lambda: NetStatus(True, True, "no default route"))
    return cfg_path, logged


def test_run_pretty_output_and_every_metric_number_is_logged(setup, capsys):
    cfg_path, logged = setup
    code = cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert code == 0
    for part in ("OFFLINE ✓", "SUMMARY", "QUIZ", "Answer key", "METRICS", "Reading level: Class"):
        assert part in out
    assert out.index("QUIZ") < out.index("Answer key")
    assert "chlorophyll" not in out[out.index("QUIZ"):out.index("Answer key")]  # answers only in the key
    assert len(logged) == 1
    record = json.dumps(logged[0])
    metrics_part = out[out.index("METRICS"):]
    shown = re.findall(r"\d+(?:\.\d+)?", metrics_part.split("Logged to")[0])
    logged_numbers = set(re.findall(r"\d+(?:\.\d+)?", record))
    missing = [n for n in shown if n not in logged_numbers]
    assert not missing, f"numbers on screen but not in runs.jsonl record: {missing}"


def test_use_cache_shows_saved_lesson_marked_cached(setup, capsys, monkeypatch):
    cfg_path, logged = setup
    args = ["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path)]
    assert cli.main(args) == 0                                  # live: saved to the cache
    first_run = logged[0]["run_id"]
    capsys.readouterr()
    monkeypatch.setattr(cli, "run", lambda *a, **k: pytest.fail("cache hit must not run the model"))
    assert cli.main(args + ["--use-cache"]) == 0
    out = " ".join(re.sub(r"[│╭╮╰╯─]", " ", capsys.readouterr().out).split())  # undo panel borders/wrapping
    assert f"CACHED result of run {first_run}" in out and "no new inference" in out
    assert "Inference: on this device" not in out
    assert logged[-1]["phase"] == "5-lesson-cached" and logged[-1]["cached_from_run"] == first_run


def test_cache_is_not_used_without_the_flag(setup, capsys):
    cfg_path, logged = setup
    args = ["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path)]
    cli.main(args)
    cli.main(args)
    assert [r["phase"] for r in logged] == ["5-lesson", "5-lesson"]


def test_cache_key_changes_with_inputs(setup):
    from kalike import cache
    cfg = load_config(setup[0])
    k = cache.cache_key(PASSAGE, 6, cfg)
    assert k == cache.cache_key(PASSAGE + "  ", 6, cfg)          # whitespace only: same lesson
    assert k != cache.cache_key(PASSAGE, 7, cfg)
    assert k != cache.cache_key(PASSAGE.replace("Green", "Red"), 6, cfg)


def test_run_json_output(setup, capsys):
    cfg_path, logged = setup
    code = cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["lesson"]["passed"] is True and len(data["lesson"]["questions"]) == 3
    assert data["metrics"] == logged[0]


def test_network_on_is_shown_honestly(setup, capsys, monkeypatch):
    cfg_path, _ = setup
    monkeypatch.setattr(cli, "network_status", lambda: NetStatus(False, True, "default route via wlan0"))
    cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert "OFFLINE ✓" not in out and "NETWORK ON" in out and "wlan0" in out


@pytest.mark.parametrize("change,needle", [
    ("missing_passage", "Passage file not found"),
    ("empty_passage", "is empty"),
    ("missing_binary", "build_runner_host.sh"),
    ("missing_model", "No model files found"),
])
def test_setup_errors_are_friendly(setup, capsys, tmp_path, change, needle):
    cfg_path, _ = setup
    passage = PASSAGE_FILE
    if change == "missing_passage":
        passage = tmp_path / "nope.txt"
    elif change == "empty_passage":
        passage = tmp_path / "empty.txt"
        passage.write_text("  \n")
    elif change == "missing_binary":
        (tmp_path / "llama_main").unlink()
    elif change == "missing_model":
        (tmp_path / "m.pte").unlink()
    code = cli.main(["run", "--passage", str(passage), "--grade", "6", "--config", str(cfg_path)])
    raw = capsys.readouterr().out
    out = " ".join(re.sub(r"[│╭╮╰╯─]", " ", raw).split())  # undo panel borders and line wrapping
    assert code == 2 and needle in out and "Traceback" not in out
    assert "Fix" in out or change == "missing_passage"


def test_unknown_model_lists_names(setup, capsys):
    cfg_path, _ = setup
    assert cli.main(["run", "--passage", str(PASSAGE_FILE), "--grade", "6", "--config", str(cfg_path),
                     "--model", "gpt"]) == 2
    assert "Unknown model 'gpt'" in capsys.readouterr().out


def test_metrics_record_fields(setup):
    cfg_path, _ = setup
    cfg = load_config(cfg_path)
    mock = MockRunner({"Rewrite this text": SUMMARY_OK, "Make a quiz": QUIZ_OK}, name="lead")
    lesson = run(PASSAGE, 6, cfg, runners={"lead": mock}, log_path=None)
    m = lesson_metrics(lesson, PASSAGE, cfg, net=NetStatus(True, True, "no default route"), host="laptop")
    assert m["host"] == "laptop" and m["models"] == ["lead"] and m["quantisation"] == {"lead": "spinquant"}
    assert m["pte_mb"] == {"lead": 3.0} and m["threads"] == 4
    assert m["summary"]["attempts"] == 1 and m["quiz"]["attempts"] == 1
    assert m["grounding_avg"] is not None and len(m["grounding"]) == 3
    assert m["readability"]["summary"]["fk_grade"] < m["readability"]["passage"]["fk_grade"]
    assert m["network"]["offline"] is True


def test_reading_stats():
    r = reading_stats(PASSAGE)
    assert r.words == 234 and r.sentences == 22 and r.class_level == 6
    assert reading_stats("").words == 0


def _routes(tmp_path, v4, v6=""):
    a, b = tmp_path / "route", tmp_path / "ipv6_route"
    a.write_text("Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\n" + v4)
    b.write_text(v6)
    return a, b


def test_netcheck_default_route_means_online(tmp_path):
    a, b = _routes(tmp_path, "eth0\t00000000\t017012AC\t0003\t0\t0\t0\t00000000\n")
    s = network_status(a, b)
    assert s.offline is False and s.checked and "eth0" in s.detail


def test_netcheck_no_default_route_means_offline(tmp_path):
    lo_reject = ("00000000000000000000000000000000 00 00000000000000000000000000000000 00 "
                 "00000000000000000000000000000000 ffffffff 00000001 00000000 00200200       lo\n")
    a, b = _routes(tmp_path, "eth0\t007012AC\t00000000\t0001\t0\t0\t0\t00F0FFFF\n", lo_reject)
    s = network_status(a, b)
    assert s.offline is True and s.detail == "no default route"


def test_netcheck_ipv6_default_route(tmp_path):
    v6 = ("00000000000000000000000000000000 00 00000000000000000000000000000000 00 "
          "fe800000000000000000000000000001 00000400 00000001 00000000 00000003     wlan0\n")
    a, b = _routes(tmp_path, "", v6)
    assert network_status(a, b).offline is False


def test_netcheck_cannot_check(tmp_path):
    s = network_status(tmp_path / "missing", tmp_path / "missing6")
    assert s.offline is False and s.checked is False


def test_readability_never_downloads(monkeypatch):
    import nltk
    from kalike import readability
    monkeypatch.setattr(nltk, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("download attempted")))
    assert readability.cmudict_available()            # found in vendor/nltk_data
    assert readability.reading_stats("Plants make food. Leaves are green.").words == 6


def test_missing_dictionary_is_reported_not_downloaded(monkeypatch):
    import nltk
    from kalike import readability
    monkeypatch.setattr(nltk, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("download attempted")))
    monkeypatch.setattr(readability, "cmudict_available", lambda: False)
    with pytest.raises(readability.ReadabilityUnavailable, match="vendor/nltk_data"):
        readability.reading_stats("Plants make food.")
