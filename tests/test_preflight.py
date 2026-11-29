"""Preflight tests with fake binaries and model files. No real model needed."""
import hashlib
import textwrap

import pytest

import kalike.preflight as pf
from kalike.config import load_config


@pytest.fixture
def setup(tmp_path):
    models = tmp_path / "models"
    (models / "m").mkdir(parents=True)
    pte, tok = models / "m" / "m.pte", models / "m" / "tok.json"
    pte.write_bytes(b"model-bytes")
    tok.write_text("tok")
    sums = "\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  m/{p.name}" for p in (pte, tok))
    (models / "CHECKSUMS.txt").write_text(sums + "\n")
    binary = tmp_path / "llama_main"
    binary.write_text("#!/bin/sh\necho '  -model_path (Model serialized)'\n# GLIBC_2.17 GLIBC_2.34\n")
    binary.chmod(0o755)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(textwrap.dedent("""
        runner:
          binary: llama_main
          flags: {model: a, tokenizer: b, prompt: c, max_new_tokens: d, temperature: e, threads: f}
        models:
          - {name: m, family: qwen3, pte: models/m/m.pte, tokenizer: models/m/tok.json, quantisation: q}
    """))
    return load_config(cfg), tmp_path


def by_name(checks):
    return {c.name: c for c in checks}


def test_glibc_needed_reads_highest_version(setup):
    _, root = setup
    assert pf._glibc_needed(root / "llama_main") == "2.34"


def test_binary_checks_pass(setup, monkeypatch):
    cfg, _ = setup
    monkeypatch.setattr(pf, "_glibc_system", lambda: "2.36")
    c = by_name(pf.check_binary(cfg))
    assert c["GLIBC"].status == pf.OK and c["llama_main runs"].status == pf.OK


def test_glibc_too_old_is_a_failure_with_fix(setup, monkeypatch):
    cfg, _ = setup
    monkeypatch.setattr(pf, "_glibc_system", lambda: "2.31")
    c = by_name(pf.check_binary(cfg))["GLIBC"]
    assert c.status == pf.FAIL and "build_runner_pi.sh" in c.fix


def test_missing_shared_library_message(setup):
    cfg, root = setup
    (root / "llama_main").write_text("#!/bin/sh\necho 'error while loading shared libraries: libllama_runner.so' >&2\nexit 127\n")
    c = by_name(pf.check_binary(cfg))["llama_main runs"]
    assert c.status == pf.FAIL and "libllama_runner.so next to llama_main" in c.fix


def test_missing_binary(setup):
    cfg, root = setup
    (root / "llama_main").unlink()
    [c] = pf.check_binary(cfg)
    assert c.status == pf.FAIL and "not found" in c.detail


def test_checksums_match_and_mismatch(setup):
    cfg, root = setup
    assert all(c.status == pf.OK for c in pf.check_models(cfg, hash_files=True))
    (root / "models" / "m" / "m.pte").write_bytes(b"corrupted")
    c = by_name(pf.check_models(cfg, hash_files=True))["m model"]
    assert c.status == pf.FAIL and "does NOT match" in c.detail


def test_fast_mode_skips_hashing_and_smoke(setup, monkeypatch):
    cfg, root = setup
    (root / "models" / "m" / "m.pte").write_bytes(b"corrupted")   # would fail if hashed
    monkeypatch.setattr(pf, "check_smoke", lambda c: pytest.fail("smoke test must not run with --fast"))
    checks = pf.run_preflight(cfg, fast=True)
    assert by_name(checks)["m model"].status == pf.OK and "skipped" in by_name(checks)["m model"].detail
    assert "Smoke test" not in by_name(checks)


def test_missing_model_file(setup):
    cfg, root = setup
    (root / "models" / "m" / "tok.json").unlink()
    c = by_name(pf.check_models(cfg, hash_files=False))["m tokenizer"]
    assert c.status == pf.FAIL and "RUN_ON_PI.md" in c.fix


def test_python_and_dictionary_checks():
    c = by_name(pf.check_python())
    assert c["Python packages"].status == pf.OK and c["Reading-level dictionary"].status == pf.OK
