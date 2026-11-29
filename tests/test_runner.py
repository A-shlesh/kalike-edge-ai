"""Runner tests. No model or real binary needed: tests/fake_llama_main.py stands in for llama_main."""
import os
import sys
import textwrap
from pathlib import Path

import pytest

from kalike.config import load_config
from kalike.prompts import chat_prompt
from kalike.runner import LlamaMainRunner, MockRunner, RunnerError, extract_answer, parse_stats

FIXTURES = Path(__file__).parent / "fixtures"
LLAMA_OUT = (FIXTURES / "llama_main_output.txt").read_text()
QWEN_OUT = (FIXTURES / "llama_main_output_qwen3.txt").read_text()
SMOKE_Q = "What is the capital of France? Answer in one word."


# ---------- parse_stats (against real captured output) ----------

def test_parse_stats_real_llama_output():
    s = parse_stats(LLAMA_OUT)
    assert s["prompt_tokens"] == 21
    assert s["generated_tokens"] == 3
    assert s["model_load_s"] == pytest.approx(6.186)
    assert s["ttft_s"] == pytest.approx(0.412)
    assert s["inference_s"] == pytest.approx(0.557)
    assert s["decode_tok_s"] == pytest.approx(20.6897)
    assert s["prefill_tok_s"] == pytest.approx(50.9709)


def test_parse_stats_real_qwen_output():
    s = parse_stats(QWEN_OUT)
    assert s["prompt_tokens"] == 23
    assert s["generated_tokens"] == 3


def test_parse_stats_drops_impossible_timings():
    # Real case (arm64 emulation): TTFT came out as 20191.9 s in a 68 s run.
    bad = LLAMA_OUT.replace('"first_token_ms":1794486018827', '"first_token_ms":1794506210777')
    s = parse_stats(bad, wall_time_s=68.0)
    assert "ttft_s" not in s and s["dropped_stats"] == ["ttft_s"]
    assert s["model_load_s"] == pytest.approx(6.186)       # good timings are kept
    assert "dropped_stats" not in parse_stats(LLAMA_OUT, wall_time_s=10.0)


def test_parse_stats_missing_or_broken():
    assert parse_stats("no stats here") == {}
    assert parse_stats("PyTorchObserver {not json") == {}


# ---------- extract_answer ----------

def test_extract_answer_real_llama_output():
    assert extract_answer(LLAMA_OUT, chat_prompt("llama3", SMOKE_Q), "llama3") == "Paris."


def test_extract_answer_real_qwen_output():
    assert extract_answer(QWEN_OUT, chat_prompt("qwen3", SMOKE_Q), "qwen3") == "Paris."


def test_extract_answer_falls_back_to_family_anchor_when_echo_differs():
    # Echo that does not match the prompt byte-for-byte: the assistant header is used instead.
    echoed = LLAMA_OUT.replace("capital", "capitol")
    assert extract_answer(echoed, chat_prompt("llama3", SMOKE_Q), "llama3") == "Paris."


def test_extract_answer_drops_broken_utf8_from_runner():
    # Real case: llama_main printed 3 of the 4 bytes of an emoji before <|im_end|>.
    raw = b"PROMPTWhat can I do for you today? \xf0\x9f\x98<|im_end|>\n\nPyTorchObserver {}"
    out = raw.decode("utf-8", errors="replace")
    assert extract_answer(out, "PROMPT", "qwen3") == "What can I do for you today?"


def test_extract_answer_strips_think_block_and_tokens():
    out = "PROMPT<think>hmm</think>\n\nThe answer.<|im_end|>\n\nPyTorchObserver {}"
    assert extract_answer(out, "PROMPT", "qwen3") == "The answer."


# ---------- LlamaMainRunner with the fake binary ----------

@pytest.fixture
def fake_setup(tmp_path):
    """A config pointing at a fake llama_main and dummy model files."""
    binary = tmp_path / "llama_main"
    binary.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).parent / 'fake_llama_main.py'} \"$@\"\n")
    binary.chmod(0o755)
    (tmp_path / "m.pte").write_bytes(b"x" * 1024)
    (tmp_path / "tok.model").write_text("tok")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(textwrap.dedent("""
        runner:
          binary: llama_main
          flags: {model: --model_path, tokenizer: --tokenizer_path, prompt: --prompt,
                  max_new_tokens: --max_new_tokens, temperature: --temperature, threads: --cpu_threads}
        models:
          - {name: fake, family: llama3, pte: m.pte, tokenizer: tok.model, quantisation: test}
        generation: {threads: 2, seq_len: 2048, temperature: 0, timeout_s: 10}
    """))
    return load_config(cfg)


def test_runner_end_to_end_with_fake_binary(fake_setup, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "ok")
    r = LlamaMainRunner(fake_setup.lead, fake_setup)
    res = r.generate(chat_prompt("llama3", SMOKE_Q), max_new_tokens=16)
    assert res.ok, res.error
    assert res.text == "Paris."
    assert res.stats["generated_tokens"] == 3
    assert res.peak_rss_mb > 10  # the fake holds ~20 MB
    assert res.wall_time_s > 0
    assert "Registering" in res.raw_stderr


def test_runner_command_uses_config_flags(fake_setup):
    r = LlamaMainRunner(fake_setup.lead, fake_setup)
    cmd = r.command("-starts with dash", 16, 0.0)
    assert "--prompt=-starts with dash" in cmd
    assert "--cpu_threads=2" in cmd
    assert "--temperature=0.0" in cmd


def test_runner_caps_max_new_tokens_to_seq_len(fake_setup, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "ok")
    r = LlamaMainRunner(fake_setup.lead, fake_setup)
    seen = []
    monkeypatch.setattr(r, "command", lambda p, n, t: seen.append(n) or LlamaMainRunner.command(r, p, n, t))
    r.generate("p", max_new_tokens=10_000)
    assert seen == [2047]


def test_runner_timeout_kills_process(fake_setup, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "sleep")
    r = LlamaMainRunner(fake_setup.lead, fake_setup, timeout_s=1)
    res = r.generate("p", 8)
    assert not res.ok
    assert "timed out after 1 s" in res.error
    assert res.wall_time_s < 5


def test_runner_nonzero_exit_reports_stderr(fake_setup, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "fail")
    res = LlamaMainRunner(fake_setup.lead, fake_setup).generate("p", 8)
    assert not res.ok
    assert "exited with code 1" in res.error
    assert "Failed to load model" in res.error


def test_silent_failure_gets_a_useful_message():
    # Real stderr (Phase 9): a truncated .pte makes llama_main exit 1 with only tokenizer log lines.
    from kalike.runner import exit_error
    stderr = ("I tokenizers:regex.cpp:40] Registering override fallback regex\n"
              "E0000 00:00:1794540736.898327 73094 re2.cc:237] Error parsing '((?i:'s|'t)': invalid perl operator: (?!\n"
              "I tokenizers:re2_regex.cpp:23] Re2 failed to compile regex\nThis may be ok if a fallback regex is used.\n"
              "I tokenizers:regex_lookahead.cpp:26] Creating PCRE2 regex\n")
    msg = exit_error(1, stderr)
    assert "without an error message" in msg and "kalike preflight" in msg and "re2" not in msg.lower()


def test_runner_missing_files_give_fix_message(fake_setup):
    (fake_setup.lead.pte).unlink()
    with pytest.raises(RunnerError, match="model file .* not found.*Fix"):
        LlamaMainRunner(fake_setup.lead, fake_setup)


def test_runner_missing_binary(fake_setup):
    fake_setup.binary.unlink()
    with pytest.raises(RunnerError, match="llama_main not found.*build_runner_host.sh"):
        LlamaMainRunner(fake_setup.lead, fake_setup)


# ---------- MockRunner ----------

def test_mock_runner_matches_substring_and_records_calls():
    m = MockRunner({"capital": "Paris."}, default="?")
    assert m.generate("the capital of France", 8).text == "Paris."
    assert m.generate("something else", 8).text == "?"
    assert m.calls == ["the capital of France", "something else"]


def test_mock_runner_list_replies_in_order_last_repeats():
    m = MockRunner({"quiz": ["bad", "good"]})
    assert [m.generate("quiz", 8).text for _ in range(3)] == ["bad", "good", "good"]
    assert m.generate("quiz", 8).ok


def test_cli_reports_unknown_model_without_traceback(capsys):
    from kalike.runner import main
    assert main(["--model", "nope", "--prompt", "hi", "--no-log"]) == 2
    assert "Unknown model 'nope'" in capsys.readouterr().err
