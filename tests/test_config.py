"""Config loading, host detection and chat templates."""
import textwrap

import pytest

from kalike.config import DEFAULT_CONFIG, ConfigError, detect_host, load_config
from kalike.prompts import chat_prompt


def test_repo_config_loads_and_lead_is_qwen3_17b():
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.lead.name == "qwen3_17b"
    assert [m.name for m in cfg.models] == ["qwen3_17b", "llama32_1b"]
    assert cfg.model("qwen3_06b").in_fallback_chain is False
    assert cfg.generation["seq_len"] >= 1024
    assert cfg.generation["temperature"] == 0
    assert cfg.generation["retry_temperature"] == 0.3
    assert cfg.lead.pte.is_absolute()


def test_unknown_model_lists_names():
    with pytest.raises(ConfigError, match="qwen3_17b, llama32_1b"):
        load_config(DEFAULT_CONFIG).model("gpt5")


def _write(tmp_path, body):
    p = tmp_path / "c.yaml"
    p.write_text(textwrap.dedent(body))
    return p


FLAGS = "{model: a, tokenizer: b, prompt: c, max_new_tokens: d, temperature: e, threads: f}"


def test_bad_family_rejected(tmp_path):
    p = _write(tmp_path, f"""
        runner: {{binary: x, flags: {FLAGS}}}
        models: [{{name: m, family: gpt, pte: a, tokenizer: b, quantisation: q}}]
    """)
    with pytest.raises(ConfigError, match="family 'gpt'"):
        load_config(p)


def test_duplicate_names_rejected(tmp_path):
    m = "{name: m, family: qwen3, pte: a, tokenizer: b, quantisation: q}"
    p = _write(tmp_path, f"""
        runner: {{binary: x, flags: {FLAGS}}}
        models: [{m}]
        extra_models: [{m}]
    """)
    with pytest.raises(ConfigError, match="Duplicate"):
        load_config(p)


def test_missing_flags_rejected(tmp_path):
    p = _write(tmp_path, """
        runner: {binary: x, flags: {model: a}}
        models: [{name: m, family: qwen3, pte: a, tokenizer: b, quantisation: q}]
    """)
    with pytest.raises(ConfigError, match="needs 'binary' and flags"):
        load_config(p)


@pytest.mark.parametrize(
    "text,expected",
    [("Raspberry Pi 5 Model B Rev 1.0\x00", "pi5"), ("Raspberry Pi 4 Model B Rev 1.4\x00", "pi4"),
     ("Raspberry Pi 3 Model B\x00", "pi"), ("Some board", "laptop")],
)
def test_detect_host(tmp_path, text, expected):
    f = tmp_path / "model"
    f.write_text(text)
    assert detect_host(f) == expected


def test_detect_host_no_device_tree(tmp_path):
    assert detect_host(tmp_path / "missing") == "laptop"


def test_llama3_template_snapshot():
    assert chat_prompt("llama3", "Hi", system="Be brief.") == (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def test_qwen3_template_snapshot_thinking_off_without_no_think():
    p = chat_prompt("qwen3", "Hi")
    assert p == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert "/no_think" not in p


def test_unknown_family():
    with pytest.raises(ValueError):
        chat_prompt("gpt", "Hi")
