"""Bench tests with mock runners: grid, logging, medians, results files, findings. No model needed."""
import json
import textwrap
from pathlib import Path

import pytest

import kalike.cli as cli
from kalike.bench import (BenchPlan, collect_passages, estimate_seconds, findings, latest_bench_per_host,
                          run_bench, summarise)
from kalike.config import load_config
from kalike.runner import GenerationResult, MockRunner

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = ROOT / "data" / "passages"
SUMMARY_OK = ("Plants make their own food. They need sunlight, water and carbon dioxide. "
              "Leaves turn these into a sugar called glucose.")
QUIZ_OK = json.dumps({"questions": [
    {"type": "recall", "q": "What is the green pigment in leaves called?", "answer": "chlorophyll"},
    {"type": "fill_blank", "q": "Carbon dioxide enters the leaves through tiny pores called ____.", "answer": "stomata"},
    {"type": "true_false", "q": "Plants are called producers because they make food.", "answer": "True"},
]})


class TimedMock(MockRunner):
    """MockRunner that also reports llama_main-style stats and a fixed memory figure."""

    def __init__(self, name, tok_s, **kw):
        super().__init__({"Rewrite this text": SUMMARY_OK, "Make a quiz": QUIZ_OK}, name=name, **kw)
        self.tok_s = tok_s

    def generate(self, prompt, max_new_tokens, temperature=None):
        r = super().generate(prompt, max_new_tokens, temperature)
        return GenerationResult(text=r.text, raw_stdout=r.text, raw_stderr="", wall_time_s=2.0,
                                stats={"model_load_s": 1.5, "ttft_s": 0.5, "decode_tok_s": self.tok_s},
                                peak_rss_mb=1000.0, model=self.name)


@pytest.fixture
def cfg(tmp_path):
    for f in ("a.pte", "b.pte"):
        (tmp_path / f).write_bytes(b"x" * 2**20)
    (tmp_path / "tok").write_text("t")
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent("""
        runner:
          binary: llama_main
          flags: {model: a, tokenizer: b, prompt: c, max_new_tokens: d, temperature: e, threads: f}
        models:
          - {name: alpha, family: llama3, pte: a.pte, tokenizer: tok, quantisation: q4}
          - {name: beta, family: qwen3, pte: b.pte, tokenizer: tok, quantisation: 8da4w}
        generation: {threads: 4, temperature: 0, retry_temperature: 0.3}
        pipeline: {retries: 2}
    """))
    return load_config(p)


def test_collect_passages_quick_and_grades(tmp_path):
    full = collect_passages([PASSAGES], quick=False, default_grade=6)
    assert len(full) == 10 and full[3] == (PASSAGES / "04.txt", 9)
    quick = collect_passages([PASSAGES], quick=True, default_grade=6)
    assert [p.name for p, _ in quick] == ["01.txt", "02.txt"] and [g for _, g in quick] == [6, 5]
    extra = tmp_path / "event.txt"
    extra.write_text("Some passage.")
    both = collect_passages([PASSAGES, extra], quick=True, default_grade=7)
    assert both[-1] == (extra, 7) and len(both) == 3
    with pytest.raises(FileNotFoundError):
        collect_passages([tmp_path / "nope"], False, 6)


def test_run_bench_grid_logging_and_results_file(cfg, tmp_path):
    # The mock's summary and quiz are about photosynthesis, so use passage 01 twice: on another passage
    # the validator rightly rejects them and retries.
    p01 = (PASSAGES / "01.txt", 6)
    plan = BenchPlan([p01, p01], ["alpha", "beta"], [1, 4], 2)
    assert plan.total_runs == 16
    runners = {"alpha": TimedMock("alpha", 20.0), "beta": TimedMock("beta", 10.0)}
    log, out_dir = tmp_path / "runs.jsonl", tmp_path / "results"
    records, out = run_bench(plan, cfg, log_path=log, results_dir=out_dir, host="laptop",
                             runners=runners, progress=lambda s: None)
    assert len(records) == 16
    assert {r["phase"] for r in records} == {"6-bench"} and len({r["bench_id"] for r in records}) == 1
    lessons = [json.loads(line) for line in log.read_text().splitlines() if '"6-bench"' in line]
    assert len(lessons) == 16
    attempts = [json.loads(line) for line in log.read_text().splitlines() if '"4-pipeline' in line]
    assert len(attempts) == 32 and all(a["bench_id"] == records[0]["bench_id"] for a in attempts)
    text = out.read_text()
    assert "## Host: laptop" in text and "| alpha | q4 | 1 |" in text and "### Findings" in text
    rows = summarise(records)
    assert [(r["model"], r["threads"], r["n"]) for r in rows] == [("alpha", 1, 4), ("alpha", 4, 4),
                                                                   ("beta", 1, 4), ("beta", 4, 4)]
    assert rows[0]["tok_s"] == 20.0 and rows[0]["pte_mb"] == 1.0 and rows[0]["first_try_pct"] == 100
    # a second bench never overwrites the first results file
    _, out2 = run_bench(BenchPlan(plan.passages[:1], ["alpha"], [4], 1), cfg, log_path=log,
                        results_dir=out_dir, host="laptop", runners=runners, progress=lambda s: None)
    assert out2 != out and out.exists() and out2.exists()


def test_no_fallback_in_bench(cfg, tmp_path):
    bad = MockRunner({"Rewrite this text": SUMMARY_OK, "Make a quiz": "no json"}, name="alpha")
    beta = TimedMock("beta", 10.0)
    plan = BenchPlan([(PASSAGES / "01.txt", 6)], ["alpha"], [4], 1)
    records, _ = run_bench(plan, cfg, log_path=tmp_path / "r.jsonl", results_dir=tmp_path,
                           host="laptop", runners={"alpha": bad, "beta": beta}, progress=lambda s: None)
    assert records[0]["passed"] is False and beta.calls == []   # beta never used


def test_interrupt_writes_partial_results(cfg, tmp_path):
    class Stop(TimedMock):
        def generate(self, *a, **k):
            if len(self.calls) >= 2:
                raise KeyboardInterrupt
            return super().generate(*a, **k)
    plan = BenchPlan([(PASSAGES / "01.txt", 6)] * 2, ["alpha"], [4], 1)
    records, out = run_bench(plan, cfg, log_path=tmp_path / "r.jsonl", results_dir=tmp_path,
                             host="laptop", runners={"alpha": Stop("alpha", 20.0)}, progress=lambda s: None)
    assert len(records) == 1 and "Interrupted after 1 of 2 lessons." in out.read_text()


def _rec(model, threads, e2e, tok, ram, first, passed=True, host="laptop", bench="b1", ts="2026-11-12T10:00:00"):
    return {"phase": "6-bench", "host": host, "bench_id": bench, "timestamp": ts, "models": [model],
            "quantisation": {model: "q"}, "threads": threads, "pte_mb": {model: 100.0},
            "summary": {"model_load_s": 1.0, "ttft_s": 0.5, "decode_tok_s": tok}, "end_to_end_s": e2e,
            "peak_rss_mb": ram, "grounding_avg": 95.0, "first_try_pass": first, "passed": passed,
            "passage_id": "01", "readability": {"passage": {"fk_grade": 6.0}, "summary": {"fk_grade": 4.0}}}


def test_summarise_uses_medians_and_percentages():
    rows = summarise([_rec("m", 4, 10, 20, 900, True), _rec("m", 4, 30, 10, 1100, False),
                      _rec("m", 4, 20, 15, 1000, False, passed=False)])
    r = rows[0]
    assert (r["e2e_s"], r["tok_s"], r["ram_mb"], r["n"]) == (20, 15, 1000, 3)
    assert (r["first_try_pct"], r["pass_pct"], r["fk_drop"]) == (33, 67, 2.0)


def test_findings_state_only_numbers():
    rows = summarise([_rec("a", 1, 50, 8, 900, False), _rec("a", 4, 30, 16, 950, True), _rec("b", 4, 40, 12, 1500, False)])
    text = "\n".join(findings(rows))
    assert "Fastest end-to-end: a with 4 threads, median 30" in text
    assert "a generation speed by threads: 1 threads 8 tok/s, 4 threads 16 tok/s; fastest at 4 threads." in text
    assert "Lowest peak RAM: a, median 900" in text


def test_latest_bench_per_host(tmp_path):
    log = tmp_path / "r.jsonl"
    rows = [_rec("m", 4, 1, 1, 1, True, host="laptop", bench="old", ts="2026-11-10T10:00:00"),
            _rec("m", 4, 1, 1, 1, True, host="laptop", bench="new", ts="2026-11-12T10:00:00"),
            _rec("m", 4, 1, 1, 1, True, host="pi5", bench="pi", ts="2026-11-11T10:00:00")]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    latest = latest_bench_per_host(log)
    assert {h: b for h, (b, _) in latest.items()} == {"laptop": "new", "pi5": "pi"}


def test_estimate_uses_earlier_runs(tmp_path):
    log = tmp_path / "r.jsonl"
    log.write_text("\n".join(json.dumps({**_rec("m", 4, e, 1, 1, True), "phase": "5-lesson"}) for e in (60, 80, 100)))
    plan = BenchPlan([(Path("x"), 6)] * 2, ["m", "other"], [4], 1)
    total, basis = estimate_seconds(plan, "laptop", log)
    assert total == 80 * 2 + 90 * 2 and "median of 3 earlier runs" in basis and "assumed" in basis


def test_cli_bench_dry_run(capsys):
    code = cli.main(["bench", "--quick", "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0 and "lessons = 2 passages" in out and "Estimated time" in out
